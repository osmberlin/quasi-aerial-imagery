"""Co-registration of frames with verified evidence: `coregister_frames.py --method verified`.

Why not one optical-flow shift per pair: at 5 m between photos the flow is noise, and a height or tilt error of a
camera moves its picture of the ground by an amount that grows with the distance. So:

1. Per pair of photos up to PAIR_M apart, the overlap (ground labels only, both cameras within RANGE_M) is cut into six
   blocks: left/right of the line between the cameras x near a/middle/near b. For each block the masked normalised
   cross-correlation c of the band-passed luminance is computed for all shifts up to SEARCH_M. Its log-likelihood
   -KAPPA/2 * area * ln(1 - c^2) is kept as a surface, not reduced to its peak: a line leaves its own direction open by
   itself, and a chance peak is one hill among others.
2. All photos are solved together. Photo i samples the ground at p + s_i(p) with r = p - camera and
       s_i(p) = t + rot * perp(r) + scale * r + (H + r r^T / H) * tilt
   (shift, heading error, height error, roll/pitch error), maximising the sum of the surfaces at s_b(p) - s_a(p) minus a
   pull of every parameter to 0 (SIGMA). Because each photo is pulled to 0 on its own, a chain of pairs cannot carry a
   street away. A surface never goes below 0, so one wrong pair has a limited vote.
3. Check: the solution of one half of the blocks (chequered) is scored on the other half and vice versa. A photo whose
   held-out gain, summed over its pairs, is below --min-gain keeps its position, and so does one that would move the
   ground by more than --max-shift-m at 5 m; the rest are solved again.
--control replaces every pair by a copy displaced 1.8-3.5 m along the road: the share of photos that pass there is the
false-match rate (about one in five at the default --min-gain 0.5, one in ten at 1.5; those photos have weak evidence and move
little). Straight lines still fit after such a displacement, so it is rather too high than too low.

Output per photo: [east, north, rot, scale, q_east, q_north] with s(p) = (east, north) + rot * perp(r) + scale * r + r (r . q),
the six-value form of the renderer's --frame-offsets; [0, 0] for photos that stay.
"""
from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from scipy.fft import irfft2, next_fast_len, rfft2
from scipy.ndimage import gaussian_filter
from scipy.optimize import minimize
from scipy.spatial import cKDTree

from render_ground_ortho import GROUND_FOR_RANGE, GROUND_NAMES_FOR_RANGE, LABEL_GROUPS

RANGE_M = 7.0            # cells used around each camera
PAIR_M = (0.2, 9.0)      # distance between the cameras of a pair
BAND_M = (0.05, 0.4)     # band pass (Gaussian sigmas)
SEARCH_M = 0.6
MIN_PAIR_M2, MIN_BLOCK_M2 = 2.0, 0.25
KAPPA = 1.5              # independent samples per m2; higher values make the two halves of a pair contradict each other
HEIGHT_M = 1.95          # only shapes the pull of the tilt terms
SIGMA = np.array([0.1, 0.1, 0.006, 0.025, 0.005, 0.005])  # m, m, rad, height error / height, rad, rad
SMOOTH_M = (0.125, 0.06, 0.03)  # blur of the surfaces, coarse to fine
FOLD = np.array([1, 0, 1, 0, 1, 0], bool)


def ground_ids(labels: Path) -> np.ndarray:
    names = {int(k): v for k, v in json.loads((labels / "labels.json").read_text()).items()}
    ground = {n for g in GROUND_FOR_RANGE for n in LABEL_GROUPS[g]} | set(GROUND_NAMES_FOR_RANGE)
    lut = np.zeros(256, bool)
    lut[[i for i, n in names.items() if n in ground]] = True
    return lut


def bandpass(im, ok, gsd):
    m = ok.astype(np.float32)
    lo, hi = (cv2.GaussianBlur(im * m, (0, 0), s / gsd) / np.maximum(cv2.GaussianBlur(m, (0, 0), s / gsd), 1e-3) for s in BAND_M)
    return (lo - hi) * m


def load(folder: Path, index: dict, ground, jobs: int):
    """Per photo: (y0, x0, band-passed log luminance as int8, valid), cropped to RANGE_M around the camera."""
    gsd, r = index["gsd"], int(RANGE_M / index["gsd"]) + 2

    def one(item):
        name, f = item
        cy, cx = int((index["n1"] - f["cam"][1]) / gsd) - f["y0"], int((f["cam"][0] - index["e0"]) / gsd) - f["x0"]
        ys, xs = max(cy - r, 0), max(cx - r, 0)
        win = (slice(ys, max(cy + r + 1, 0)), slice(xs, max(cx + r + 1, 0)))
        with np.load(folder / f"{Path(name).stem}.npz") as z:
            ok = z["ok"][win] & (z["d"][win] <= RANGE_M * 10)
            if ground is not None and "raw" in z:
                ok = ok & ground[z["raw"][win]]
            lum = np.log(cv2.cvtColor(z["patch"][win], cv2.COLOR_BGR2GRAY).astype(np.float32) + 8) * 240
        b = np.clip(bandpass(lum, ok, gsd), -100, 100).round().astype(np.int8)
        return f["y0"] + ys, f["x0"] + xs, b, cv2.erode(ok.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    with ThreadPoolExecutor(jobs) as pool:
        return list(pool.map(one, index["frames"].items()))


def surface(a, ma, b, mb, r, min_cells):
    """(n, c) for all shifts d in -r..r: cells used and correlation of a(x) with b(x + d); b has a rim of r cells."""
    shape = [next_fast_len(n, True) for n in b.shape]
    a, ma, b, mb = (v.astype(np.float32) for v in (a, ma, b, mb))
    fa, fma, fa2 = (np.conj(rfft2(v, shape)) for v in (a * ma, ma, a * a * ma))
    fb, fmb, fb2 = (rfft2(v, shape) for v in (b * mb, mb, b * b * mb))
    n, sa, sb, saa, sbb, sab = (irfft2(p, shape)[:2 * r + 1, :2 * r + 1] for p in
                                (fma * fmb, fa * fmb, fma * fb, fa2 * fmb, fma * fb2, fa * fb))
    m = np.maximum(n, 1)
    c = (sab - sa * sb / m) / np.sqrt(np.maximum(saa - sa ** 2 / m, 1) * np.maximum(sbb - sb ** 2 / m, 1))
    return n, np.where(n < min_cells, 0, c)


def pair_blocks(index, cams, data, a, b, displaced=0.0):
    """Six log-likelihood surfaces of a pair and the mean position of their cells, or None if the overlap is too small."""
    gsd = index["gsd"]
    r, ppm = int(round(SEARCH_M / gsd)), gsd ** -2
    (ya, xa, ia, oa), (yb, xb, ib, ob) = data[a], data[b]
    v = cams[b] - cams[a]
    length = np.hypot(*v)
    u = v / length
    yb, xb = yb - int(round(displaced * u[1] / gsd)), xb + int(round(displaced * u[0] / gsd))
    y0, x0, y1, x1 = max(ya, yb), max(xa, xb), min(ya + ia.shape[0], yb + ib.shape[0]), min(xa + ia.shape[1], xb + ib.shape[1])
    if y1 - y0 < 5 or x1 - x0 < 5:
        return None
    sa = (slice(y0 - ya, y1 - ya), slice(x0 - xa, x1 - xa))
    both = oa[sa] & ob[y0 - yb:y1 - yb, x0 - xb:x1 - xb]
    if both.sum() < MIN_PAIR_M2 * ppm:
        return None
    east = (index["e0"] + (np.arange(x0, x1) + 0.5) * gsd - cams[a][0])[None]
    north = (index["n1"] - (np.arange(y0, y1) + 0.5) * gsd - cams[a][1])[:, None]
    third = np.digitize(east * u[0] + north * u[1] - length / 2, [-1, 1])
    block = np.where(u[0] * north - u[1] * east > 0, 0, 3) + third
    surf, pos = np.zeros((6, 2 * r + 1, 2 * r + 1), np.float32), np.zeros((6, 2))
    pos[:] = cams[a]
    for k in range(6):
        ys, xs = np.nonzero(both & (block == k))
        if len(ys) < MIN_BLOCK_M2 * ppm:
            continue
        pos[k] += east[0, xs].mean(), north[ys, 0].mean()
        by, bx = slice(ys.min(), ys.max() + 1), slice(xs.min(), xs.max() + 1)
        ma = oa[sa][by, bx] & (block[by, bx] == k)
        qy, qx = y0 + by.start - yb, x0 + bx.start - xb  # window of b with a rim of r cells, zero outside its patch
        h, w = ma.shape[0] + 2 * r, ma.shape[1] + 2 * r
        b_im, b_ok = np.zeros((h, w), np.int8), np.zeros((h, w), bool)
        ty, tx = slice(max(qy - r, 0), min(qy - r + h, ib.shape[0])), slice(max(qx - r, 0), min(qx - r + w, ib.shape[1]))
        to = (slice(ty.start - qy + r, ty.stop - qy + r), slice(tx.start - qx + r, tx.stop - qx + r))
        b_im[to], b_ok[to] = ib[ty, tx], ob[ty, tx]
        n, c = surface(ia[sa][by, bx], ma, b_im, b_ok, r, MIN_BLOCK_M2 * ppm)
        surf[k] = -KAPPA / 2 * n / ppm * np.log(1 - np.clip(c, 0, 0.99) ** 2)
    return surf, pos


def basis(rel):
    """(m, 2, 6): displacement of the sampling point at rel = (east, north) from the camera, per parameter."""
    x, y = rel[:, 0], rel[:, 1]
    o, i, h = 0 * x, 0 * x + 1, HEIGHT_M
    cols = [(i, o), (o, i), (-y, x), (x, y), (h + x * x / h, x * y / h), (x * y / h, h + y * y / h)]
    return np.stack([np.stack(c, -1) for c in cols], -1)


def lookup(surf, d, gsd):
    """Bilinear value and gradient (per metre east, north) of each surface at its shift d; flat outside the search range."""
    r, m = surf.shape[1] // 2, np.arange(len(surf))
    u, v = d[:, 0] / gsd + r, -d[:, 1] / gsd + r
    uc, vc = np.clip(u, 0, 2 * r - 1e-6), np.clip(v, 0, 2 * r - 1e-6)
    i, j = uc.astype(int), vc.astype(int)
    fu, fv = uc - i, vc - j
    p00, p01, p10, p11 = surf[m, j, i], surf[m, j, i + 1], surf[m, j + 1, i], surf[m, j + 1, i + 1]
    val = (p00 * (1 - fu) + p01 * fu) * (1 - fv) + (p10 * (1 - fu) + p11 * fu) * fv
    gu = ((p01 - p00) * (1 - fv) + (p11 - p10) * fv) * (u == uc) / gsd
    gv = -((p10 - p00) * (1 - fu) + (p11 - p01) * fu) * (v == vc) / gsd
    return val, np.stack([gu, gv], 1)


class Network:
    """The blocks of all pairs: solve for the photos, score a solution."""

    def __init__(self, cams, gsd, a, b, surf, pos):
        self.n, self.gsd = len(cams), gsd
        self.block = np.tile(np.arange(6), len(a))
        self.a, self.b, self.surf = np.repeat(a, 6), np.repeat(b, 6), surf.reshape(-1, *surf.shape[2:])
        pos = pos.reshape(-1, 2)
        self.ba, self.bb = basis(pos - cams[self.a]), basis(pos - cams[self.b])
        self.used = self.surf.max((1, 2)) > 0

    def shift(self, x, m):
        return np.einsum("mck,mk->mc", self.bb[m], x[self.b[m]]) - np.einsum("mck,mk->mc", self.ba[m], x[self.a[m]])

    def solve(self, mask, free):
        m, sig = np.nonzero(mask & self.used)[0], SIGMA * free[:, None]
        x = np.zeros(self.n * 6)
        for smooth in SMOOTH_M:
            surf = gaussian_filter(self.surf[m], (0, smooth / self.gsd, smooth / self.gsd), mode="nearest")

            def cost(x):
                val, grad = lookup(surf, self.shift(x.reshape(-1, 6) * sig, m), self.gsd)
                g = np.zeros((self.n, 6))
                np.add.at(g, self.b[m], np.einsum("mck,mc->mk", self.bb[m], grad))
                np.add.at(g, self.a[m], -np.einsum("mck,mc->mk", self.ba[m], grad))
                return 0.5 * (x @ x) - val.sum(), x - (g * sig).ravel()
            x = minimize(cost, x, jac=True, method="L-BFGS-B", options={"maxiter": 300}).x
        return x.reshape(-1, 6) * sig

    def heldout_gain(self):
        """Per photo: gain in log-likelihood on the half of the blocks that its solution did not see, both ways."""
        gain, free = np.zeros(self.n), np.ones(self.n)
        for fold in (FOLD, ~FOLD):
            x = self.solve(fold[self.block], free)
            m = np.nonzero(~fold[self.block] & self.used)[0]
            surf = gaussian_filter(self.surf[m], (0, SMOOTH_M[-1] / self.gsd, SMOOTH_M[-1] / self.gsd), mode="nearest")
            d = self.shift(x, m)
            g = lookup(surf, d, self.gsd)[0] - lookup(surf, 0 * d, self.gsd)[0]
            gain += np.bincount(self.a[m], g, self.n) + np.bincount(self.b[m], g, self.n)
        return gain


def find_pairs(cams):
    """Pairs by distance, in frame order."""
    pairs = cKDTree(cams).query_pairs(PAIR_M[1], output_type="ndarray").reshape(-1, 2)
    pairs = pairs[np.hypot(*(cams[pairs[:, 0]] - cams[pairs[:, 1]]).T) >= PAIR_M[0]]
    return pairs[np.lexsort((pairs[:, 1], pairs[:, 0]))]


def run(args, index) -> int:
    names = list(index["frames"])
    cams = np.array([index["frames"][n]["cam"] for n in names], float).reshape(-1, 2)
    n, gsd, jobs = len(names), index["gsd"], max(args.jobs, 1)
    data = load(args.patches, index, ground_ids(args.labels) if args.labels else None, jobs)
    pairs = find_pairs(cams)
    away = np.zeros(len(pairs))
    if args.control:
        rng = np.random.default_rng(0)
        away = rng.choice([-1, 1], len(pairs)) * rng.uniform(1.8, 3.5, len(pairs))
    with ThreadPoolExecutor(jobs) as pool:
        found = list(pool.map(lambda q: pair_blocks(index, cams, data, *q[0], q[1]), zip(pairs, away)))
    del data
    keep = [k for k, f in enumerate(found) if f is not None]
    offsets, moved, linked = {name: [0.0, 0.0] for name in names}, np.zeros(n, bool), np.zeros(n, bool)
    info = {"method": "verified", "frames": n, "pairs": len(keep)}
    if keep:
        pairs = pairs[keep]
        linked[pairs] = True
        net = Network(cams, gsd, pairs[:, 0], pairs[:, 1], np.stack([found[k][0] for k in keep]), np.stack([found[k][1] for k in keep]))
        del found
        gain, every = net.heldout_gain(), np.ones(len(net.a), bool)
        moved = gain >= args.min_gain
        ring = np.array([[5 * np.cos(t), 5 * np.sin(t)] for t in np.arange(8) * np.pi / 4])
        reach = lambda x: np.hypot(*np.einsum("rck,nk->crn", basis(ring), x)).max(0)  # largest move of the ground 5 m away
        for _ in range(3):  # a photo that would go too far stays; the others are solved again without it
            x = net.solve(every, moved.astype(float))
            far = reach(x) > args.max_shift_m
            if not far.any():
                break
            moved &= ~far
        x[~moved | far] = 0
        moved &= ~far
        for i in np.nonzero(moved)[0]:
            q = x[i, 4:] / HEIGHT_M
            offsets[names[i]] = [round(float(v), 4) for v in x[i, :2] + HEIGHT_M * x[i, 4:]] + [round(float(v), 6) for v in (*x[i, 2:4], *q)]
        # step between the photos of a pair at the middle between them, as the solution sees it
        mid = (cams[net.a] + cams[net.b])[::6] / 2
        step = np.einsum("mck,mk->mc", basis(mid - cams[net.b[::6]]), x[net.b[::6]]) - np.einsum("mck,mk->mc", basis(mid - cams[net.a[::6]]), x[net.a[::6]])
        both = moved[net.a[::6]] | moved[net.b[::6]]
        pct = lambda v, q: [round(float(p), 4) for p in np.percentile(v, q)] if len(v) else None
        info |= {"heldout_gain_p10_p50_p90": pct(gain[linked], [10, 50, 90]),
                 "photo_move_at_5m_p50_p90_max": pct(reach(x)[moved], [50, 90, 100]),
                 "pair_step_removed_m_p50_p90": pct(np.hypot(*step[both].T), [50, 90]),
                 "height_error_share_p50_abs": pct(np.abs(x[moved, 3]), [50])}
    info |= {"photos_with_pairs": int(linked.sum()), "photos_corrected": int(moved.sum())}
    if args.control:
        info["control"] = "pairs displaced on purpose: photos_corrected / photos_with_pairs is the false-match rate"
    args.output.write_text(json.dumps(offsets, indent=0))
    args.output.with_suffix(".info.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info))
    return 0
