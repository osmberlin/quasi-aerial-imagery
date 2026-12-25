"""A smooth displacement field that puts the ground images of align_models.py on the reference orthophoto everywhere,
not only where road markings are.

The place of a long model follows GPS, whose error drifts by metres along the ride but by only about 0.2 m per 100 m.
So the evidence of many weak matches may be added up along the ride:

1. tile_maps(): every 24 m tile of a ground image is compared with the reference at all shifts up to SEARCH: masked
   correlation of edge directions (blind to brightness and tone) and of two colour ratios. Vehicles, people and their
   surroundings are masked by the labels, dark tree crowns and shadows in the reference by their grey value.
2. posterior(): the tiles of models that are tied to each other form a tree (nearest neighbours along the streets).
   Belief propagation gives for every tile the probability of each shift, given all tiles and the drift DRIFT.
3. Trust: a place is good if the spread of that probability is small, the tiles within about 60 m really match there
   (`evidence`) and two disjoint halves of the tiles agree. With the reference moved to a wrong place, 0.6 % of the
   ground passes.
4. smooth(): a Gaussian process through the good places. In between and beyond it follows its neighbours, far away
   the mean of the group. A group without a good place takes the displacement of other groups near it, if there are
   any and it is not anchored by markings; otherwise it keeps its shift.
"""
from __future__ import annotations

import math

import cv2
import numpy as np
from affine import Affine
from rasterio.enums import Resampling
from rasterio.vrt import WarpedVRT
from rasterio.windows import Window, from_bounds
from scipy.fft import irfft2, next_fast_len, rfft2
from scipy.sparse.csgraph import minimum_spanning_tree

G = 0.2                 # matching grid (m), the pixel size of DOP20
TILE, SEARCH = 24.0, 4.0
N, R = round(TILE / G), round(SEARCH / G)
BLOCK, MARGIN = 8, 100  # tiles read at once per axis; pixels around them for the filters and the search
VEHICLE, PERSON = 5, 6  # label groups of render_ground_ortho.py
WEIGHTS = {"dir1": 1.0, "dir2": 1.0, "green": 0.5, "blue": 0.5}
GAIN = 0.13             # height of the correlation peak at the true place, in sd of the map, per sqrt(m2) of ground
DRIFT = 0.17            # sd per axis of the change of the displacement over 36 m (marking patches of a 1.4 km model)
PRIOR = 2.0, 1.2        # sd (m) of the displacement against GPS (first round) and against the median of the area
GOOD_SD, GOOD_EVIDENCE, GOOD_HALVES = 0.25, 4.0, 0.8
GOOD_SHIFT = SEARCH - 0.5   # matches at the rim of the search window are mostly false
FIELD_SD, FIELD_LENGTH = 0.9, 500.0   # Matern 3/2 of the final field, from the same marking patches
MAX_GRADIENT = 0.01     # so that no straight kerb bends visibly
STEP = 20.0             # grid of the field in shifts.json; between its points bilinear


# ---- 1. matching ----------------------------------------------------------------------------------

def _blur(x, sd):
    return cv2.GaussianBlur(x, (0, 0), sd / G)


def _band(im, ok, lo, hi):
    m = ok.astype(np.float32)
    f = lambda s: _blur(im * m, s) / np.maximum(_blur(m, s), 1e-3)
    return (f(lo) - f(hi)) * m


def features(rgb: np.ndarray, ok: np.ndarray) -> dict:
    """{name: [channels]} of an RGB image on the matching grid; `ok`: pixels that show something."""
    rgb = rgb.astype(np.float32)
    grey = _blur(_band(np.log(rgb.mean(0) + 10) * 50, ok, 0.15, 3.0), 0.2)
    gx, gy = cv2.Sobel(grey, cv2.CV_32F, 1, 0), cv2.Sobel(grey, cv2.CV_32F, 0, 1)
    m = np.hypot(gx, gy)
    m = m / (m + 1.5 * (np.median(m[ok]) if ok.any() else 1.0) + 1e-3) * cv2.erode(ok.astype(np.uint8), np.ones((5, 5), np.uint8))
    a = np.arctan2(gy, gx)
    r, g, b = rgb
    s = (rgb.sum(0) + 30) / 100
    return {"dir1": [m * np.cos(a), m * np.sin(a)], "dir2": [m * np.cos(2 * a), m * np.sin(2 * a)],
            "green": [np.clip(_band((2 * g - r - b) / s, ok, 0.3, 3.0), -8, 8)],
            "blue": [np.clip(_band((r - b) / s, ok, 0.3, 3.0), -8, 8)]}


def correlation(a, ma, b, mb, r: int) -> np.ndarray:
    """Masked normalised correlation of the channels a (h, w) with b (h + 2r, w + 2r) for all shifts up to r pixels.
    [r + dy, r + dx]: b shows at (x + dx, y + dy) what a shows at (x, y). Few common pixels lower the value."""
    size = next_fast_len(ma.shape[0] + 2 * r), next_fast_len(ma.shape[1] + 2 * r)
    f = lambda z: rfft2(z, size)
    c = lambda p, q: irfft2(np.conj(p) * q, size)[:2 * r + 1, :2 * r + 1]
    fa, fb = f(ma), f(mb)
    n = np.maximum(c(fa, fb), 1)
    num = va = vb = 0
    for x, y in zip(a, b):
        p, q = f(x * ma), f(y * mb)
        sa, sb = c(p, fb), c(fa, q)
        num = num + c(p, q) - sa * sb / n
        va = va + c(f(x * x * ma), fb) - sa * sa / n
        vb = vb + c(fa, f(y * y * mb)) - sb * sb / n
    return num / np.sqrt(np.maximum(va, 1e-3) * np.maximum(vb, 1e-3)) * np.sqrt(n / max(ma.sum(), 1))


def _standard(z):
    return (z - z.mean()) / (z.std() + 1e-3)


def tile_maps(src, labels, ref, affine: Affine) -> tuple[np.ndarray, np.ndarray]:
    """Tiles of one ground raster (rasterio datasets src and labels) whose map coordinates are moved by `affine`.
    Returns (x, y, ground m2, column, row of the tile) and the correlation maps in sd of each map."""
    b = src.bounds
    q = np.array([affine * p for p in ((b.left, b.top), (b.right, b.top), (b.right, b.bottom), (b.left, b.bottom))])
    c0, c1 = math.floor(q[:, 0].min() / TILE), math.ceil(q[:, 0].max() / TILE)
    r0, r1 = math.floor(-q[:, 1].max() / TILE), math.ceil(-q[:, 1].min() / TILE)
    t = Affine(G, 0, c0 * TILE - MARGIN * G, 0, -G, -r0 * TILE + MARGIN * G)
    kw = dict(crs=src.crs, src_crs=src.crs, transform=t, width=(c1 - c0) * N + 2 * MARGIN, height=(r1 - r0) * N + 2 * MARGIN)
    tiles, maps, size = [], [], BLOCK * N + 2 * MARGIN
    with WarpedVRT(src, src_transform=affine * src.transform, resampling=Resampling.average, **kw) as vi, \
            WarpedVRT(labels, src_transform=affine * labels.transform, resampling=Resampling.mode, **kw) as vl:
        for br in range(0, r1 - r0, BLOCK):
            for bc in range(0, c1 - c0, BLOCK):
                w, h = min(size, kw["width"] - bc * N), min(size, kw["height"] - br * N)
                win = Window(bc * N, br * N, w, h)
                im = vi.read(window=win)
                ok = im[3] > 250
                if ok.sum() * G * G < 30:
                    continue
                use = ok & ~np.isin(vl.read(1, window=win), (VEHICLE, PERSON))
                use = cv2.erode(use.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(np.float32)
                x, y = t * (bc * N, br * N)
                dop = ref.read((1, 2, 3), window=from_bounds(x, y - h * G, x + w * G, y, ref.transform), out_shape=(3, h, w),
                               boundless=True, fill_value=0, resampling=Resampling.bilinear)
                there = dop.sum(0) > 0
                dark = cv2.morphologyEx((dop.mean(0) < 60).astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)) > 0
                see = (there & ~dark).astype(np.float32)
                fa = fb = None
                for i in range(MARGIN, h - MARGIN, N):
                    for j in range(MARGIN, w - MARGIN, N):
                        inner = slice(i, i + N), slice(j, j + N)
                        outer = slice(i - R, i + N + R), slice(j - R, j + N + R)
                        mask = use[inner]
                        area = float(mask.sum()) * G * G
                        if area < 30 or see[outer].mean() < 0.05:
                            continue
                        if fa is None:
                            fa, fb = features(im[:3], ok), features(dop, there)
                        z = sum(k * _standard(correlation([v[inner] for v in fa[c]], mask, [v[outer] for v in fb[c]], see[outer], R))
                                for c, k in WEIGHTS.items())
                        yy, xx = np.nonzero(mask)
                        tiles.append((x + (j + xx.mean() + 0.5) * G, y - (i + yy.mean() + 0.5) * G, area,
                                      c0 + bc + (j - MARGIN) // N, r0 + br + (i - MARGIN) // N))
                        maps.append(_standard(z).astype(np.float32))
    return np.array(tiles).reshape(-1, 5), np.array(maps, np.float32).reshape(-1, 2 * R + 1, 2 * R + 1)


# ---- 2. probability of the displacement -------------------------------------------------------------

_DY, _DX = np.mgrid[R:-R - 1:-1, -R:R + 1] * G   # displacement (m) of each cell of a map


def peak_height(area):
    return GAIN * np.sqrt(np.minimum(area, 500.0))


def tile_likelihood(maps, area):
    """Log likelihood ratio of a known peak in unit noise; the floor lets a tile that shows something else be outvoted."""
    h = peak_height(area)[:, None, None]
    return np.log(0.05 + np.exp(h * np.minimum(maps, 5.0) - h * h / 2)).astype(np.float32)


def patch_likelihood(d):
    """A marking patch found at displacement d: right in most cases, to 0.25 m."""
    return np.log(0.1 + np.exp(-((_DX - d[0]) ** 2 + (_DY - d[1]) ** 2) / (2 * 0.25 ** 2))).astype(np.float32)


def posterior(xy, logs, prior, prior_sd):
    """Mean and sd per axis of the displacement at every place xy (n, 2), whose own evidence is logs (n, k, k)."""
    n = len(xy)
    own = logs - (((_DX - prior[0]) ** 2 + (_DY - prior[1]) ** 2) / (2 * prior_sd ** 2) / min(n, 12)).astype(np.float32)
    dist = np.linalg.norm(xy[:, None] - xy[None], axis=2)
    tree = minimum_spanning_tree(dist + 1e-3).tocoo()  # a graph with loops would count evidence twice and be too sure
    near = [[] for _ in range(n)]
    for i, j in zip(tree.row, tree.col):
        near[i].append(j); near[j].append(i)
    parent, order = {0: None}, [0]
    for i in order:
        for j in near[i]:
            if j not in parent:
                parent[j] = i
                order.append(j)
    inbox = [{} for _ in range(n)]

    def send(i, j):
        b = own[i] + sum((v for k, v in inbox[i].items() if k != j), np.float32(0))
        sd = max(DRIFT * math.sqrt(dist[i, j] / 36) / G, 0.35)
        p = np.log(cv2.GaussianBlur(np.exp(b - b.max()), (0, 0), sd, borderType=cv2.BORDER_CONSTANT) + 1e-12)
        inbox[j][i] = p - p.max()
    for i in reversed(order[1:]):
        send(i, parent[i])
    for i in order[1:]:
        send(parent[i], i)
    mean, sd = np.zeros((n, 2)), np.zeros(n)
    for i in range(n):
        b = (own[i] + sum(inbox[i].values(), np.float32(0))).astype(float)
        p = np.exp(b - b.max())
        p /= p.sum()
        k = np.unravel_index(cv2.blur(p, (5, 5)).argmax(), p.shape)
        w = p * (np.hypot(_DX - _DX[k], _DY - _DY[k]) <= 0.7)
        mean[i] = (w * _DX).sum() / w.sum(), (w * _DY).sum() / w.sum()
        sd[i] = math.sqrt((p * ((_DX - mean[i, 0]) ** 2 + (_DY - mean[i, 1]) ** 2)).sum() / 2)
    return mean, sd


class Places:
    """The evidence of one group of models, collected per 24 m cell, and its displacement there."""

    def __init__(self, tiles, maps, patches=()):
        """patches: (x, y, dx, dy) of marking patches after the placement of the model."""
        cell, self.of = np.unique(tiles[:, 3:5].astype(int), axis=0, return_inverse=True)
        self.of = self.of.ravel()
        self.tiles, self.maps, self.half = tiles, maps, cell.sum(1) % 2
        self.area = np.bincount(self.of, tiles[:, 2])
        self.xy = np.stack([np.bincount(self.of, tiles[:, i] * tiles[:, 2]) / self.area for i in (0, 1)], 1)
        self.logs = np.zeros((len(cell), *maps.shape[1:]), np.float32)
        np.add.at(self.logs, self.of, tile_likelihood(maps, tiles[:, 2]))
        for p in patches:
            i = np.linalg.norm(self.xy - p[:2], axis=1).argmin()
            if np.linalg.norm(self.xy[i] - p[:2]) < TILE:
                self.logs[i] += patch_likelihood(p[2:4])

    def solve(self, prior, prior_sd):
        self.d, self.sd = posterior(self.xy, self.logs, prior, prior_sd)
        a, b = (posterior(self.xy, self.logs * (self.half == h)[:, None, None], prior, prior_sd) for h in (0, 1))
        self.halves, self.halves_sd = np.linalg.norm(a[0] - b[0], axis=1), np.maximum(a[1], b[1])
        # height of the maps at the solution, summed over the neighbourhood, in sd of such a sum
        h = peak_height(self.tiles[:, 2])
        z = np.array([cv2.remap(m, np.float32([[d[0] / G + R]]), np.float32([[R - d[1] / G]]), cv2.INTER_LINEAR)[0, 0]
                      for m, d in zip(self.maps, self.d[self.of])])
        k = np.exp(-(np.linalg.norm(self.xy[:, None] - self.tiles[None, :, :2], axis=2) / 60) ** 2) * h
        self.evidence = (k * np.minimum(z, 5.0)).sum(1) / np.sqrt((k * k).sum(1))
        self.matched = (self.sd < GOOD_SD) & (self.evidence > GOOD_EVIDENCE) & (np.abs(self.d).max(1) < GOOD_SHIFT)
        self.good = self.matched & (self.halves < GOOD_HALVES)
        return self


# ---- 3. the field -----------------------------------------------------------------------------------

def smooth(xy, d, sd):
    """Gaussian process through displacements d at xy; returns a function of positions (n, 2)."""
    def kernel(a, b):
        r = math.sqrt(3) * np.linalg.norm(a[:, None] - b[None], axis=2) / FIELD_LENGTH
        return FIELD_SD ** 2 * (1 + r) * np.exp(-r)
    var = (1.5 * np.maximum(sd, 0.1)) ** 2
    mean = np.average(d, axis=0, weights=1 / var)
    a = np.linalg.solve(kernel(xy, xy) + np.diag(var), d - mean)
    return lambda q: mean + kernel(np.asarray(q, float).reshape(-1, 2), xy) @ a


def gradient(f, xy) -> float:
    """Largest change of the displacement per metre in any direction near xy."""
    jac = np.stack([(f(xy + e) - f(xy - e)) / 10 for e in (np.array([5.0, 0]), np.array([0, 5.0]))], 2)
    return float(np.linalg.norm(jac, 2, axis=(1, 2)).max())


def limited(xy, d, sd):
    """smooth(), with the observations trusted less until MAX_GRADIENT holds."""
    while gradient(f := smooth(xy, d, sd), xy) > MAX_GRADIENT:
        sd = np.maximum(sd, 0.1) * 1.5
    return f


def to_grid(f, bounds, places) -> dict:
    """The field over bounds (left, bottom, right, top) as written to shifts.json, see README.md."""
    x0, y0 = (math.floor(v / STEP) - 1 for v in bounds[:2])
    x1, y1 = (math.ceil(v / STEP) + 1 for v in bounds[2:])
    xx, yy = np.meshgrid(np.arange(x0, x1 + 1) * STEP, np.arange(y0, y1 + 1) * STEP)
    q = np.column_stack([xx.ravel(), yy.ravel()])
    d = np.vstack([f(p) for p in np.array_split(q, len(q) // 5000 + 1)])
    dist = np.linalg.norm(q[:, None] - places.xy[None], axis=2)
    near = dist.argmin(1)
    good = places.good[near] & (dist[np.arange(len(q)), near] < 1.5 * TILE)
    put = lambda v, n: np.round(v, n).reshape(xx.shape).tolist()
    return {"origin": [x0 * STEP, y0 * STEP], "step": STEP, "dx": put(d[:, 0], 3), "dy": put(d[:, 1], 3),
            "good": good.astype(int).reshape(xx.shape).tolist()}


def estimate(groups: list[dict]) -> list[dict]:
    """groups: {"places": Places, "moved": mean displacement (2,) of the group by its present placement, "anchored": bool}.
    Adds "field" (function of positions after the present placement, or None) and "source"."""
    for sd, rounds in zip(PRIOR, (0, 1)):
        seen = [g["places"].d[g["places"].good] + g["moved"] for g in groups if rounds]
        seen = np.vstack(seen) if seen else np.zeros((0, 2))
        if rounds and not len(seen):
            break  # nothing matches anywhere
        centre = np.median(seen, 0) if len(seen) else np.zeros(2)
        for g in groups:
            g["places"].solve(centre - g["moved"], sd)
    found = [(g["places"].xy[g["places"].good], g["places"].d[g["places"].good] + g["moved"]) for g in groups]
    for g in groups:
        p, k = g["places"], g["places"].good
        g["field"], g["source"] = None, "none"
        if k.any():
            g["field"], g["source"] = limited(p.xy[k], p.d[k], p.sd[k]), "reference"
        elif not g["anchored"]:
            xy, d = (np.vstack([f[i] for f in found]) for i in (0, 1))
            r = np.linalg.norm(p.xy[:, None] - xy[None], axis=2).min(0) if len(xy) else np.zeros(0)
            if (r < 150).any():  # models of one ride: 0.5 m per axis apart at 50 m, 0.7 m at 100 m
                g["field"], g["source"] = (lambda v: lambda q: np.repeat(v[None], len(np.asarray(q).reshape(-1, 2)), 0))(
                    np.average(d[r < 150], axis=0, weights=np.exp(-r[r < 150] / 50)) - g["moved"]), "neighbours"
    return groups
