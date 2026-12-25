"""Group the rays of one COLMAP model into physical signs, independent of the class (README-v2, step 1)."""
from __future__ import annotations

import heapq
import math
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

from .solve import SIZE_DEFAULT, SIZE_SIGMA, facing_of, ray_sigma, solve_point

RANGE = (1.2, 32.0)     # camera to sign (m)
HEIGHT = (-1.7, 5.0)    # sign relative to the camera (m); signs on mast arms hang up to 5.5 m above ground
SIZE_LIM = (0.18, 1.9)  # height of one sign (m)
MIN_ANGLE = 3.0         # smallest angle between two rays that may start a sign (deg)
GATE = 7.0              # a ray belongs to a sign within this many sigma ...
GATE_MAX = 0.55        # ... and never further off than this (m)
FRONT = math.radians(82)  # a face is seen only from less than this off its normal
PAIRS_PER_DET = 14
MIN_SUPPORT = 0.8       # summed support (1 per perfect detection) of a new sign: two rays must fit well, three may be so-so
SINGLE_ANGLE = 4.0      # below this angle between its rays (deg) the position rests on the size of the sign
SINGLE_BOX = 35         # px: sign seen from one place only
FV = 1280 / 2 / math.tan(math.radians(36))   # focal length of the detector views (px)
MISS_RANGE = (2.0, 18.0)          # a photo in this range (m) ...
MISS_ANGLE = math.radians(55)     # ... less than this off the face ...
MISS_BOX = 30.0                   # ... with the sign at least this high (px) should have a box
RIDE_S = 900.0                    # photos of one ride (s)
DOUBLE_M = 0.4                    # m, see fold_doubles()
TINY = (-0.5, 0.2)                # log of size / class size, and the largest spread of the class, see ghost()
BEHIND = math.radians(0.5)        # a ray that passes another sign this close may as well be a box of that sign
GHOST_FAR = 12.0                  # m, see is_ghost()


class ClassIndex:
    """Class names <-> columns of the vote matrix."""
    def __init__(self):
        self.names, self.ix = [], {}

    def col(self, name):
        if name not in self.ix:
            self.ix[name] = len(self.names)
            self.names.append(name)
        return self.ix[name]


@dataclass
class Rays:
    """Detections of one model as arrays (one row per entry of frame_entries)."""
    c: np.ndarray
    d: np.ndarray
    ang_h: np.ndarray
    ang_w: np.ndarray
    box_h: np.ndarray
    conf: np.ndarray
    frame: np.ndarray      # index into the frames of the model
    V: np.ndarray          # (n, classes) votes
    weak: np.ndarray
    sure: np.ndarray
    ref: list              # (frame stem, row dict)
    cams: np.ndarray = None    # (n, 3) all photos of the model that went through the detector, also those without a box
    cam_frame: np.ndarray = None   # their index into the frames of the model
    cam_time: np.ndarray = None    # capture time (s)
    cam_dead: np.ndarray = None    # (n, 3) Model.dead of these photos, zero for a good one


@dataclass
class Sign:
    pos: np.ndarray
    cov: np.ndarray
    size: float
    members: list
    resid: np.ndarray
    facing: float
    facing_sd: float
    votes: np.ndarray
    angle: float           # largest horizontal angle between two of its rays (deg)
    single: bool = False   # position rests on the size prior
    model: int = -1
    cam_z: float = 0.0
    extra: dict = field(default_factory=dict)
    tiny: bool = False       # few boxes, far too small for its class: see tiny()


def build_rays(model, conv, run, classes: ClassIndex) -> Rays:
    from .poses import erp_dirs
    c, d, meta, fr, ref = [], [], [], [], []
    for stem, j in run.items():
        k = model.index.get(stem)
        if k is None or not j["rows"]:
            continue
        uv = np.array([[r["u"], r["v"]] for r in j["rows"]])
        dirs = erp_dirs(conv, uv, j["w"], j["h"]) @ model.rots[k].T
        for r, dd in zip(j["rows"], dirs):
            c.append(model.centres[k]); d.append(dd / np.linalg.norm(dd)); fr.append(k); ref.append((stem, r))
            for v in r["votes"]:
                classes.col(v)
            meta.append((r["ang_h"], r["ang_w"], r["box_h"], r["conf"], r["weak"], r["sure"]))
    n = len(c)
    V = np.zeros((n, len(classes.names)))
    for i, (_, r) in enumerate(ref):
        for name, p in r["votes"].items():
            V[i, classes.ix[name]] = p
    m = np.array(meta, float).reshape(-1, 6)
    ran = np.array([k for k, f in enumerate(model.frames) if f in run], int)
    times = model.times if model.times is not None else np.zeros(len(model.frames))
    return Rays(np.array(c).reshape(-1, 3), np.array(d).reshape(-1, 3), m[:, 0], m[:, 1], m[:, 2], m[:, 3],
                np.array(fr, int), V, m[:, 4] > 0, m[:, 5] > 0, ref, model.centres[ran].reshape(-1, 3), ran, times[ran],
                np.array([model.dead.get(model.frames[k], np.zeros(3)) for k in ran]).reshape(-1, 3))


def class_match(a, b):
    """Soft class agreement 0.12 .. 1 of vote vectors; an unknown class neither helps nor blocks (0.55)."""
    a, b = np.atleast_2d(a), np.atleast_2d(b)
    na, nb = np.linalg.norm(a, axis=1), np.linalg.norm(b, axis=1)
    cos = (a * b).sum(1) / np.maximum(na * nb, 1e-9)
    known = np.minimum(a.sum(1), 1) * np.minimum(b.sum(1), 1)
    return known * (0.12 + 0.88 * cos) + (1 - known) * np.maximum(0.55, cos * 0.8)


def seed_pairs(R: Rays):
    """Intersections of two rays of different frames that could be one sign: (pos, i, j, size)."""
    strong = np.flatnonzero(~R.weak)
    if len(strong) < 2:
        return np.zeros((0, 3)), np.zeros((0, 2), int), np.zeros(0)
    q = cKDTree(R.c[strong, :2]).query_pairs(1.8 * RANGE[1], output_type="ndarray")
    i, j = strong[q[:, 0]], strong[q[:, 1]]
    ok = R.frame[i] != R.frame[j]
    i, j = i[ok], j[ok]
    pos_all, ij_all, size_all, val_all = [], [], [], []
    for s in range(0, len(i), 400_000):
        a, b = i[s:s + 400_000], j[s:s + 400_000]
        d1, d2, w0 = R.d[a], R.d[b], R.c[a] - R.c[b]
        bb = (d1 * d2).sum(1)
        den = 1 - bb * bb
        dd, ee = (d1 * w0).sum(1), (d2 * w0).sum(1)
        den = np.where(den < 1e-6, np.nan, den)
        t1, t2 = (bb * ee - dd) / den, (ee - bb * dd) / den
        with np.errstate(invalid="ignore"):
            ok = (t1 > RANGE[0]) & (t1 < RANGE[1]) & (t2 > RANGE[0]) & (t2 < RANGE[1])
        a, b, d1, d2, t1, t2, bb = a[ok], b[ok], d1[ok], d2[ok], t1[ok], t2[ok], bb[ok]
        p1, p2 = R.c[a] + t1[:, None] * d1, R.c[b] + t2[:, None] * d2
        gap = np.linalg.norm(p1 - p2, axis=1)
        sg = np.hypot(ray_sigma(t1), ray_sigma(t2))
        h1, h2 = np.arctan2(d1[:, 1], d1[:, 0]), np.arctan2(d2[:, 1], d2[:, 0])
        ang = np.degrees(np.abs((h1 - h2 + np.pi) % (2 * np.pi) - np.pi))
        s1, s2 = 2 * np.tan(R.ang_h[a] / 2) * t1, 2 * np.tan(R.ang_h[b] / 2) * t2
        z = (p1[:, 2] + p2[:, 2]) / 2 - (R.c[a, 2] + R.c[b, 2]) / 2
        lr = np.abs(np.log(s1 / s2))
        ok = ((gap < np.minimum(6 * sg, 0.9)) & (ang > MIN_ANGLE) & (ang < 165) & (z > HEIGHT[0]) & (z < HEIGHT[1]) & (lr < 0.7)
              & (np.minimum(s1, s2) > SIZE_LIM[0]) & (np.maximum(s1, s2) < SIZE_LIM[1]))
        a, b = a[ok], b[ok]
        val = class_match(R.V[a], R.V[b]) * np.exp(-0.5 * (gap[ok] / sg[ok]) ** 2 - (lr[ok] / 0.4) ** 2)
        # nearer camera counts more: its ray error is smaller
        w1, w2 = 1 / ray_sigma(t1[ok]) ** 2, 1 / ray_sigma(t2[ok]) ** 2
        pos_all.append((p1[ok] * w1[:, None] + p2[ok] * w2[:, None]) / (w1 + w2)[:, None])
        ij_all.append(np.column_stack([a, b])); size_all.append(np.sqrt(s1[ok] * s2[ok])); val_all.append(val)
    pos, ij, size, val = map(np.concatenate, (pos_all, ij_all, size_all, val_all))
    # keep the best pairs of each detection
    keep = np.zeros(len(pos), bool)
    for col in (0, 1):
        order = np.lexsort((-val, ij[:, col]))
        g = ij[order, col]
        start = np.r_[0, np.flatnonzero(np.diff(g)) + 1] if len(g) else np.zeros(0, int)
        rank = np.arange(len(g)) - np.repeat(start, np.diff(np.r_[start, len(g)]))
        keep[order[rank < PAIRS_PER_DET]] = True
    return pos[keep], ij[keep], size[keep]


def support(R: Rays, idx, p, votes, size, alive):
    """Best detection per frame for a sign at p: (score, members). One detection per frame, all from the front."""
    idx = idx[alive[idx]]
    if not len(idx):
        return 0.0, idx
    v = p - R.c[idx]
    t = (v * R.d[idx]).sum(1)
    dist = np.linalg.norm(v, axis=1)
    r = np.sqrt(np.maximum(dist ** 2 - t ** 2, 0))
    gate = np.minimum(GATE * ray_sigma(dist), GATE_MAX)
    ok = (t > RANGE[0]) & (dist < RANGE[1]) & (r < gate)
    idx, v, dist, r, gate = idx[ok], v[ok], dist[ok], r[ok], gate[ok]
    if not len(idx):
        return 0.0, idx
    lr = np.log(2 * np.tan(R.ang_h[idx] / 2) * dist / size)
    s = (1 - (r / gate) ** 2) * np.exp(-(lr / 0.45) ** 2) * class_match(R.V[idx], np.broadcast_to(votes, R.V[idx].shape))
    s *= np.where(R.weak[idx], 0.25, 1.0)
    order = np.argsort(-s)
    _, first = np.unique(R.frame[idx[order]], return_index=True)
    best = order[first]
    best = best[s[best] > 0.03]
    if not len(best):
        return 0.0, idx[:0]
    az = np.arctan2(-v[best, 1], -v[best, 0])
    grid = np.arange(-math.pi, math.pi, math.radians(15))
    seen = np.abs((az[None] - grid[:, None] + math.pi) % (2 * math.pi) - math.pi) < FRONT
    tot = seen @ s[best]
    top = np.flatnonzero(tot > tot.max() - 1e-9)
    g = top[len(top) // 2]
    return float(tot[g]), idx[best[seen[g]]]


def make_sign(R: Rays, mem, p0, sizes=None) -> Sign:
    mem = np.asarray(mem, int)
    w = np.where(R.weak[mem], 0.3, 1.0)
    vw = R.V[mem] * (w * R.conf[mem] * np.clip(R.box_h[mem] / 40, 0.3, 2.0))[:, None]
    votes = vw.sum(0)
    votes = votes / max(votes.sum(), 1e-9)
    size = (SIZE_DEFAULT, SIZE_SIGMA)
    if sizes is not None:
        size = sizes.get(int(votes.argmax()), size)
    s = solve_point(R.c[mem], R.d[mem], R.ang_h[mem], R.box_h[mem], p0, w, size)
    v = R.c[mem] - s["pos"]
    az = np.arctan2(v[:, 1], v[:, 0])
    f, fsd = facing_of(az, R.ang_h[mem], R.ang_w[mem], w * np.clip(R.box_h[mem] / 40, 0.2, 1.5))
    da = np.abs((az[None] - az[:, None] + math.pi) % (2 * math.pi) - math.pi)
    near = np.argsort(np.hypot(v[:, 0], v[:, 1]))[:5]
    return Sign(s["pos"], s["cov"], s["size"], list(map(int, mem)), s["resid"] / s["sig"], f, fsd, votes, float(np.degrees(da.max())),
                cam_z=float(np.median(R.c[mem][near, 2])))


def misses(R: Rays, s: Sign, taken=None):
    """Photos of the same ride that should show the sign but have no box there: their distances (m). Same ride: within
    RIDE_S of a photo that shows it (temporary signs are gone on another day). `taken`: boxes that belong to other signs."""
    if R.cams is None or not len(R.cams) or s.facing_sd > math.radians(40):
        return np.zeros(0)
    mem = np.asarray(s.members)
    v = R.cams - s.pos
    dist = np.linalg.norm(v, axis=1)
    off = np.abs((np.arctan2(v[:, 1], v[:, 0]) - s.facing + math.pi) % (2 * math.pi) - math.pi)
    ok = (np.hypot(v[:, 0], v[:, 1]) > MISS_RANGE[0]) & (dist < MISS_RANGE[1]) & (off < MISS_ANGLE) & (s.size * FV / np.maximum(dist, 0.1) > MISS_BOX)
    ok &= ~np.isin(R.cam_frame, R.frame[mem])
    if R.cam_dead is not None:
        from .poses import blind
        ok &= ~blind(R.cam_dead, -v)
    t = R.cam_time[np.isin(R.cam_frame, R.frame[mem])]
    out = []
    for k in np.flatnonzero(ok):
        if not len(t) or np.abs(t - R.cam_time[k]).min() > RIDE_S:
            continue
        i = np.flatnonzero(R.frame == R.cam_frame[k])
        if len(i):
            u = s.pos - R.c[i]
            a = np.arccos(np.clip((u * R.d[i]).sum(1) / dist[k], -1, 1))
            lim = np.full(len(i), max(math.radians(2.5), 0.6 / dist[k]))
            if taken is not None:
                lim[taken[i]] = 0.6 * s.size / dist[k]
            if ((a < lim) & (class_match(R.V[i], np.broadcast_to(s.votes, R.V[i].shape)) > 0.4)).any():
                continue
            # a box of the right size exactly there, whatever its class: something stands there, only its name differs
            lr = np.abs(np.log(2 * np.tan(R.ang_h[i] / 2) * dist[k] / s.size))
            if ((a < 0.6 * s.size / dist[k]) & (lr < 0.7)).any():
                continue
        out.append(dist[k])
    return np.array(out)


def is_ghost(seen, missed) -> bool:
    """Rays of two signs far away can cross in front of both. Such a point is seen from far only, and photos that pass
    close to it show nothing. `seen`, `missed`: distances of the photos with a clear box and of those without any."""
    seen, missed = np.asarray(seen, float), np.asarray(missed, float)
    if not len(seen):
        return True
    nearer = int((missed < 0.8 * seen.min()).sum())
    if seen.min() > GHOST_FAR:
        return nearer >= max(1, 0.25 * len(seen))
    return nearer >= 3 and nearer > 0.6 * len(seen)


def behind(R: Rays, s: Sign, others) -> bool:
    """Does every clear box of `s` point at another sign of its class further away? Then those signs explain all of it.
    At least two different ones: rays to a single sign meet at that sign."""
    hit = set()
    for i in s.members:
        if R.weak[i]:
            continue
        dist, ok = np.linalg.norm(s.pos - R.c[i]), False
        for k, o in enumerate(others):
            v = o.pos - R.c[i]
            far = np.linalg.norm(v)
            if (far > dist + 1 and math.acos(max(-1.0, min(1.0, float(v @ R.d[i]) / far))) < BEHIND
                    and class_match(o.votes, s.votes)[0] > 0.4):
                hit.add(k); ok = True
        if not ok:
            return False
    return len(hit) >= 2


def tiny(R: Rays, s: Sign, size) -> bool:
    """Far too small for a class whose signs all have one size, and only few boxes say so. `size`: (height, spread)."""
    return (size is not None and not s.single and size[1] <= TINY[1] and (~R.weak[np.asarray(s.members)]).sum() <= 5
            and math.log(s.size / size[0]) < TINY[0])


def ghost(R: Rays, s: Sign, taken=None, size=None, others=()) -> bool:
    """`size`: (height, spread) of the class, once it is known: a crossing of chance is also too small. `others`: the
    other signs of the model."""
    mem = np.asarray(s.members)
    mem = mem[~R.weak[mem]]
    if len(mem) > 8:
        return False
    missed = misses(R, s, taken)
    seen = np.linalg.norm(R.c[mem] - s.pos, axis=1)
    # the crossing lies in front of the true signs, so the sign comes out too small
    small = size is not None and not s.single and math.log(s.size / size[0]) < -max(0.3, 2 * size[1])
    # far too small: enough without such a photo when other signs explain all boxes
    return is_ghost(seen, missed) or bool(small and len(missed) and missed.min() < 0.8 * seen.min()) or tiny(R, s, size) and behind(R, s, others)


def one_face(R: Rays, a: Sign, b: Sign) -> bool:
    """Do two signs at one place hold boxes of one face? Their boxes in common photos lie on each other (side by side:
    two panels). Without a common photo only nearly the same facing says so: two chevrons on one post look apart."""
    fa = {int(R.frame[i]): i for i in a.members}
    gap = [math.acos(max(-1.0, min(1.0, float(R.d[i] @ R.d[fa[int(R.frame[i])]])))) / max(R.ang_h[i], R.ang_h[fa[int(R.frame[i])]])
           for i in b.members if int(R.frame[i]) in fa]
    return float(np.median(gap)) < 0.8 if gap else angdiff(a.facing, b.facing) < math.radians(30)


def fold_doubles(R: Rays, signs, sizes=None):
    """One sign whose rays went to two: boxes of two shapes on one sign, or views from left and right that gave two
    facings. Same class and height, less than DOUBLE_M apart. Plates one above the other differ in height; back to back
    they differ in facing."""
    out = sorted(signs, key=lambda s: -len(s.members))
    k = 0
    while k < len(out):
        a = out[k]
        for b in out[k + 1:]:
            d = a.pos - b.pos
            if (math.hypot(d[0], d[1]) < DOUBLE_M and abs(d[2]) < 0.2 and angdiff(a.facing, b.facing) < math.radians(70)
                    and class_match(a.votes, b.votes)[0] > 0.6 and one_face(R, a, b)):
                best = {}
                for i in [*a.members, *b.members]:    # one box per photo: the one with more of the sign
                    f = int(R.frame[i])
                    if f not in best or (not R.weak[i], R.conf[i] * R.ang_h[i]) > (not R.weak[best[f]], R.conf[best[f]] * R.ang_h[best[f]]):
                        best[f] = i
                n = make_sign(R, sorted(best.values()), a.pos, sizes)
                n.single, n.model, n.tiny = a.single and b.single, a.model, a.tiny and b.tiny
                out[k] = a = n
                out = [o for o in out if o is not b]
        k += 1
    return out


def drop_ghosts(R: Rays, signs, sizes=None):
    """Second look once all signs are known: a box near the place may belong to a neighbour, and the size is known."""
    out = sorted(signs, key=lambda s: -len(s.members))
    for s in reversed(list(out)):
        taken = np.zeros(len(R.c), bool)
        taken[[i for o in out if o is not s for i in o.members]] = True
        if ghost(R, s, taken, (sizes or {}).get(int(s.votes.argmax())), [o for o in out if o is not s]):
            out = [o for o in out if o is not s]
    keep = {id(s) for s in out}
    return [s for s in signs if id(s) in keep]


def associate(R: Rays, sizes=None, classes: ClassIndex | None = None) -> list[Sign]:
    """All signs of one model. `sizes`: class column -> (height m, spread) learned from well seen signs."""
    n = len(R.c)
    if not n:
        return []
    alive = np.ones(n, bool)
    tree = cKDTree(R.c[:, :2])
    pos, ij, size = seed_pairs(R)
    signs: list[Sign] = []
    if len(pos):
        near = tree.query_ball_point(pos[:, :2], RANGE[1])
        near = [np.array(x, int) for x in near]
        seedV = R.V[ij[:, 0]] + R.V[ij[:, 1]]
        seedV = seedV / np.maximum(seedV.sum(1, keepdims=True), 1.0)
        heap = []
        for k in range(len(pos)):
            s, mem = support(R, near[k], pos[k], seedV[k], size[k], alive)
            if len(mem) >= 2:
                heap.append((-s, k))
        heapq.heapify(heap)
        while heap:
            neg, k = heapq.heappop(heap)
            if not (alive[ij[k, 0]] or alive[ij[k, 1]]):
                continue
            s, mem = support(R, near[k], pos[k], seedV[k], size[k], alive)
            if len(mem) < 2 or (~R.weak[mem]).sum() < 2 or s < 0.5:
                continue
            if heap and s < -heap[0][0] - 1e-9:
                heapq.heappush(heap, (-s, k))
                continue
            sg = make_sign(R, mem, pos[k], sizes)
            s2 = s
            for _ in range(3):  # refine: position, then members around it
                s2, m2 = support(R, near[k], sg.pos, sg.votes, sg.size, alive)
                if len(m2) < 2 or set(m2.tolist()) == set(sg.members):
                    break
                sg = make_sign(R, m2, sg.pos, sizes)
            if (~R.weak[sg.members]).sum() < 2 or s2 < MIN_SUPPORT or ghost(R, sg):
                continue
            alive[sg.members] = False
            signs.append(sg)
    signs = reassign(R, signs, sizes)
    signs = split_faces(R, merge_split(R, signs, sizes), sizes)
    signs = split_crossings(R, merge_split(R, signs, sizes), classes, sizes)   # a face may have two parts now
    signs = drop_ghosts(R, signs)
    signs = confirm(R, absorb_weak(R, signs + singles(R, signs, sizes), sizes), sizes)
    for s in signs:
        s.single = s.single or s.angle < SINGLE_ANGLE
    return signs


def pair_cost(R: Rays, signs, idx):
    """Cost of giving detection idx to each sign (inf where impossible)."""
    P = np.array([s.pos for s in signs])
    v = P[None] - R.c[idx][:, None]
    dist = np.linalg.norm(v, axis=2)
    t = (v * R.d[idx][:, None]).sum(2)
    r = np.sqrt(np.maximum(dist ** 2 - t ** 2, 0))
    gate = np.minimum(GATE * ray_sigma(dist), GATE_MAX)
    lr = np.log(2 * np.tan(R.ang_h[idx] / 2)[:, None] * dist / np.array([s.size for s in signs])[None])
    cm = np.stack([class_match(R.V[idx], np.broadcast_to(s.votes, R.V[idx].shape)) for s in signs], 1)
    az = np.arctan2(-v[..., 1], -v[..., 0])
    off = np.abs((az - np.array([s.facing for s in signs])[None] + math.pi) % (2 * math.pi) - math.pi)
    cost = (r / gate) ** 2 + (lr / 0.45) ** 2 - np.log(cm)
    bad = (r > gate) | (t < RANGE[0]) | (dist > RANGE[1]) | (off > math.radians(95)) | (np.abs(lr) > 0.9)
    return np.where(bad, np.inf, cost)


def reassign(R: Rays, signs, sizes, rounds=2):
    """Per frame, the best one-to-one assignment of detections to signs; signs are solved again from the result."""
    for _ in range(rounds):
        if not signs:
            return signs
        got = [[] for _ in signs]
        P = np.array([s.pos for s in signs])
        for f in np.unique(R.frame):
            idx = np.flatnonzero(R.frame == f)
            loc = np.flatnonzero(np.hypot(*(P[:, :2] - R.c[idx[0], :2]).T) < RANGE[1])
            if not len(loc):
                continue
            C = pair_cost(R, [signs[k] for k in loc], idx)
            rows, cols = linear_sum_assignment(np.where(np.isfinite(C), C, 50.0))
            for a, b in zip(rows, cols):
                if np.isfinite(C[a, b]) and C[a, b] < 5.0:
                    got[loc[b]].append(int(idx[a]))
        out = []
        for s, mem in zip(signs, got):
            if len(mem) >= 2 and (~R.weak[mem]).sum() >= 2:
                out.append(make_sign(R, mem, s.pos, sizes))
        signs = out
    return signs


def angdiff(a, b):
    return abs((a - b + math.pi) % (2 * math.pi) - math.pi)


def side_by_side(R: Rays, A: Sign, B: Sign) -> bool:
    """One photo shows both as two boxes: then they are two signs. (Two boxes on one sign, from two views, do not count.)"""
    fa = {R.frame[i]: i for i in A.members}
    for j in B.members:
        i = fa.get(R.frame[j])
        if i is not None and math.acos(float(np.clip(R.d[i] @ R.d[j], -1, 1))) > 0.6 * max(R.ang_h[i], R.ang_h[j]):
            return True
    return False


def merge_split(R: Rays, signs, sizes):
    """Join two groups of one model that are one sign: same class and facing, never seen side by side in one photo,
    closer than their errors allow. This happens where the model bends (two passes, up to 1 m apart). At one and the same
    spot the class does not matter: that is one sign read differently from two directions."""
    signs = sorted(signs, key=lambda s: -len(s.members))
    changed = True
    while changed:
        changed = False
        for a in range(len(signs)):
            for b in range(len(signs) - 1, a, -1):
                A, B = signs[a], signs[b]
                dxy = np.linalg.norm(A.pos[:2] - B.pos[:2])
                if dxy > 3.0:
                    continue
                spot = dxy < 0.35 and abs(A.pos[2] - B.pos[2]) < 0.3 and angdiff(A.facing, B.facing) < math.radians(50)
                if not (spot or same_physical(A, B, dxy, 0.5)) or side_by_side(R, A, B):
                    continue
                m = make_sign(R, A.members + B.members, A.pos if len(A.members) >= len(B.members) else B.pos, sizes)
                m.cov = m.cov + np.diag([1, 1, 0]) * dxy ** 2 / 12   # the two passes disagree by dxy
                signs[a] = m
                signs.pop(b)
                changed = True
    return signs


def split_faces(R: Rays, signs, sizes):
    """Two signs back to back on one pole, seen from a street that passes beside it: the rays span under 180 degrees, so
    they could be one sign facing the street. The width of the boxes tells: one sign is widest from the middle of the
    span and narrow at its ends, two faces along the street are the other way round."""
    out = []
    for s in signs:
        m = np.array(s.members)
        if len(m) < 4 or s.angle < 80:
            out.append(s)
            continue
        v = R.c[m] - s.pos
        az = np.arctan2(v[:, 1], v[:, 0])
        ratio = R.ang_w[m] / R.ang_h[m]
        w = np.where(R.weak[m], 0.3, 1.0) * np.clip(R.box_h[m] / 30, 0.2, 1.0)
        c = np.cos(az[None] - np.arange(-math.pi, math.pi, math.radians(5))[:, None])

        def fit(shape):   # best scale of the width per direction, near 1, and the misfit
            a0 = ((w * ratio * shape).sum(1) + 1.0) / ((w * shape ** 2).sum(1) + 1.0)
            return (w * np.minimum(((ratio - a0[:, None] * shape) / 0.15) ** 2, 9.0)).sum(1) + ((a0 - 1) / 0.25) ** 2
        one = fit(np.maximum(c, 0.1)) + (w * 9 * (c < 0)).sum(1)
        two = fit(np.maximum(np.abs(c), 0.1))
        k = int(two.argmin())
        front = c[k] > 0
        if one.min() - two[k] > 8 and min(front.sum(), (~front).sum()) >= 2 and min((~R.weak[m][front]).sum(), (~R.weak[m][~front]).sum()) >= 1:
            parts = [make_sign(R, m[q], s.pos, sizes) for q in (front, ~front)]
            out += parts
        else:
            out.append(s)
    return out


def split_crossings(R: Rays, signs, classes, sizes):
    """Far rays of different signs sometimes meet by chance. Such a group shows it by its classes: fewer than three rays,
    and less than three quarters of them, read the class of the group (five rays do not meet by chance). It is reduced to the rays that do, or given up
    (its rays may then become signs of their own). Groups seen from a median of under 10 m are kept: there the geometry
    is clear without the class. 283 and 286 count as one class here, they are often mistaken for each other."""
    V = R.V
    if classes is not None and "283" in classes.ix and "286" in classes.ix:
        V = V.copy()
        V[:, classes.ix["283"]] += V[:, classes.ix["286"]]
        V[:, classes.ix["286"]] = 0
    out = []
    for s in signs:
        m = np.array(s.members)
        w = (R.conf[m] * np.clip(R.box_h[m] / 40, 0.3, 2.0))[:, None]
        votes = (V[m] * w).sum(0)
        top = np.zeros_like(votes)
        top[votes.argmax()] = 1.0
        same = (class_match(V[m], np.broadcast_to(top, V[m].shape)) >= 0.5) & ~R.weak[m]
        if len(m) >= 5 or same.sum() >= 3 or same.mean() >= 0.75 or np.median(np.linalg.norm(R.c[m] - s.pos, axis=1)) <= 10:
            out.append(s)
        elif same.sum() == 2:
            r = make_sign(R, m[same], s.pos, sizes)
            if r.angle > 8 and r.resid.max() < GATE / 2:
                out.append(r)
    return out


def confirm(R: Rays, signs, sizes):
    """Weak boxes that no sign holds yet join a sign of two or more clear photos, at most one per sign and photo. The steps
    after reassign() form signs from clear boxes only, so this comes last."""
    used = {i for s in signs for i in s.members}
    idx = np.array([i for i in np.flatnonzero(R.weak) if i not in used], int)
    ok = [k for k, s in enumerate(signs) if not s.single and (~R.weak[s.members]).sum() >= 2]
    if not len(idx) or not ok:
        return signs
    C = pair_cost(R, [signs[k] for k in ok], idx)
    for b, k in enumerate(ok):
        C[np.isin(R.frame[idx], R.frame[signs[k].members]), b] = np.inf
    add = {}
    for f in np.unique(R.frame[idx]):
        rows = np.flatnonzero(R.frame[idx] == f)
        for a, b in zip(*linear_sum_assignment(np.where(np.isfinite(C[rows]), C[rows], 50.0))):
            if C[rows[a], b] < 5.0:
                add.setdefault(ok[b], []).append(int(idx[rows[a]]))
    for k, mem in add.items():
        signs[k] = make_sign(R, signs[k].members + mem, signs[k].pos, sizes)
    return signs


def absorb_weak(R: Rays, signs, sizes):
    """A sign placed by its size only (one photo, or nearly parallel rays) is dropped into a well placed one of its class
    when its rays pass close to that one, from the front, at a distance that fits the size of the box."""
    good = [s for s in signs if not s.single and s.angle > 8]
    poor = [s for s in signs if s.single or s.angle <= 8]
    out = []
    for w in sorted(poor, key=lambda s: -len(s.members)):
        best = None
        for k, g in enumerate(good + out):
            if np.linalg.norm(g.pos[:2] - w.pos[:2]) > 12 or float(class_match(g.votes, w.votes)[0]) < 0.5 or side_by_side(R, g, w):
                continue
            v = R.c[w.members] - g.pos
            dist = np.linalg.norm(v, axis=1)
            miss = max(_ray_miss(R, i, g.pos) for i in w.members)
            size_off = np.abs(np.log(2 * np.tan(R.ang_h[w.members] / 2) * dist / g.size)).max()
            off = max(angdiff(math.atan2(y, x), g.facing) for x, y in v[:, :2])
            if miss < min(1.2, 0.4 + 0.05 * dist.max()) and size_off < 0.45 and off < math.radians(80) and (best is None or miss < best[0]):
                best = (miss, k)
        if best is None:
            out.append(w)
            continue
        k = best[1]
        g = (good + out)[k]
        m = make_sign(R, g.members + w.members, g.pos, sizes)
        m.single = g.single
        if k < len(good):
            good[k] = m
        else:
            out[k - len(good)] = m
    return good + out


def same_physical(A: Sign, B: Sign, dxy: float, extra_sd: float) -> bool:
    """Class, facing, height and distance of two estimates are compatible with one sign."""
    if float(class_match(A.votes, B.votes)[0]) < 0.5:
        return False
    if angdiff(A.facing, B.facing) > max(math.radians(55), min(2 * math.hypot(A.facing_sd, B.facing_sd), math.radians(80))):
        return False
    if abs((A.pos[2] - A.cam_z) - (B.pos[2] - B.cam_z)) > 0.45 + 2 * math.sqrt(A.cov[2, 2] + B.cov[2, 2]):
        return False
    d = A.pos[:2] - B.pos[:2]
    C = A.cov[:2, :2] + B.cov[:2, :2] + np.eye(2) * extra_sd ** 2
    return float(d @ np.linalg.solve(C, d)) < 9.0 and dxy < 6.0


def singles(R: Rays, signs, sizes):
    """Signs that no second ray confirms: one good box with a sure class, placed by the size of its class."""
    used = {i for s in signs for i in s.members}
    left = [i for i in range(len(R.c)) if i not in used and not R.weak[i] and R.sure[i] and R.box_h[i] >= SINGLE_BOX]
    left.sort(key=lambda i: -R.box_h[i])
    out, taken = [], set()
    for i in left:
        if i in taken:
            continue
        size = (sizes or {}).get(int(R.V[i].argmax()), (SIZE_DEFAULT, SIZE_SIGMA))
        dist = float(np.clip(size[0] / (2 * math.tan(R.ang_h[i] / 2)), 1.5, RANGE[1]))
        p = R.c[i] + dist * R.d[i]
        # a sign of the same class close to the ray, already found: this box is one more view of it, not a new sign
        if any(np.linalg.norm(s.pos[:2] - R.c[i, :2]) < RANGE[1] and class_match(s.votes, R.V[i])[0] > 0.5
               and _ray_miss(R, i, s.pos) < 1.2 and abs(math.log(np.linalg.norm(s.pos - R.c[i]) / dist)) < 0.6
               and R.frame[i] not in R.frame[s.members] for s in signs):
            continue
        mem = [i]
        for j in left:   # rays too parallel to intersect, or weakly crossing ones, that look like the same sign
            if j != i and j not in taken and R.frame[j] not in R.frame[mem] and class_match(R.V[i], R.V[j])[0] > 0.6:
                dj = np.linalg.norm(p - R.c[j])
                sj = 2 * math.tan(R.ang_h[j] / 2) * dj
                if _ray_miss(R, j, p) < 0.25 + 0.1 * dj and abs(math.log(sj / size[0])) < 0.5:
                    mem.append(j)
        taken.update(mem)
        s = make_sign(R, mem, p, sizes)
        if not (HEIGHT[0] < s.pos[2] - s.cam_z < HEIGHT[1]):
            continue
        s.single = True
        out.append(s)
    return out


def _ray_miss(R, i, p):
    v = p - R.c[i]
    t = float(v @ R.d[i])
    return float(np.linalg.norm(v - t * R.d[i])) if t > 0 else 99.0


def learn_sizes(all_signs, classes: ClassIndex) -> dict:
    """Median height and spread per class from signs seen from clearly different directions."""
    by = {}
    for s in all_signs:
        if not s.single and s.angle > 20 and len(s.members) >= 3:
            by.setdefault(int(s.votes.argmax()), []).append(math.log(s.size))
    out = {}
    for k, v in by.items():
        if len(v) >= 4:
            med = float(np.median(v))
            mad = 1.48 * float(np.median(np.abs(np.array(v) - med)))
            out[k] = (math.exp(med), float(np.clip(math.hypot(mad, 0.35 / math.sqrt(len(v))), 0.12, 0.35)))
    return out
