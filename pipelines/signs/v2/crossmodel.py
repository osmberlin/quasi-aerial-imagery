"""Shifts between COLMAP models from shared photos and sign constellations, and one sign per physical sign (step 3)."""
from __future__ import annotations

import math
from collections import defaultdict

import numpy as np
from scipy.spatial import cKDTree

from .associate import Sign, angdiff, class_match
from .poses import rgo

SIGMA_ANCHORED = 0.4     # std (m, per axis) of a shift tied to DOP20 by marking patches (they agree within 0.8 m, R-248)
SIGMA_GPS = 0.6          # std of the GPS fit of one model around the GPS offset all models share; also of its rotation and
                         # scale, as the displacement at the RMS radius of the model
SIGMA_COMMON = 0.5       # std of that common offset around its expected value
SIGMA_BEND = 0.25        # a model is not rigid: std of the position of one sign relative to its model (m, per axis)
SIGMA_REL = 0.1          # the same for the reported position: signs from disjoint photos of one model differ by 0.05 m p50, 0.19 m p90
SIGMA_FIELD = (0.1, 0.3) # std of the shift, rotation and scale of a model that a field already put on the reference: with
                         # evidence of its own on at least half of the ground, and with less. It must stay on the mosaic.
SIGMA_TRUST = (0.2, 0.5) # std (m, per axis) of the place itself where the field has evidence and where it has none:
                         # held-out markings 0.22 m p50, 0.46 m p90 and 0.6 m p50, 1.0 m p90 (R-280)
SIGMA_LINK = 0.4         # overlap link of align_models.py
SIGMA_PHOTO = 0.15       # one shared photo in two models (they agree to 0.02 to 0.1 m after a similarity)
PHOTO_TIES = 10          # at most this many shared photos per model pair, spread evenly
SEARCH = 4.5             # largest offset between two models that is searched (m)
INLIER = 0.6             # signs of one constellation agree within this (m)
MERGE_MAX = 3.0          # never merge signs further apart than this after the shifts (m)


def compatible(A: Sign, B: Sign, min_class=0.5) -> bool:
    if float(class_match(A.votes, B.votes)[0]) < min_class:
        return False
    if angdiff(A.facing, B.facing) > max(math.radians(50), min(2 * math.hypot(A.facing_sd, B.facing_sd), math.radians(80))):
        return False
    dz = abs((A.pos[2] - A.cam_z) - (B.pos[2] - B.cam_z))
    return dz < 0.5 + 2 * math.sqrt(A.cov[2, 2] + B.cov[2, 2])


class Adjustment:
    """A small 2D similarity per model on top of its present position: shift, rotation and scale.

    The GPS fit leaves not only a shift: photos that two models share show scale errors of 1 to 5 % (README-v2). Rotation
    and scale are written as the displacement (m) at the RMS radius of the model, so one GPS error size fits all four.
    """
    def __init__(self, models, similarity=True):
        self.similarity = similarity
        self.centre = np.array([m.centres[:, :2].mean(0) for m in models]).reshape(-1, 2)
        self.radius = np.array([max(5.0, math.sqrt(((m.centres[:, :2] - c) ** 2).sum(1).mean())) for m, c in zip(models, self.centre)])
        self.n = len(models)
        self.p = np.zeros(4 * self.n)
        self.g = np.zeros(2)
        self.C = np.eye(4 * self.n + 2)

    def B(self, i, x):
        dx, dy = (np.asarray(x)[:2] - self.centre[i]) / self.radius[i]
        return np.array([[1, 0, -dy, dx], [0, 1, dx, dy]])

    def move(self, i, xy):
        """Positions (n, 2) in model i -> adjusted positions."""
        xy = np.atleast_2d(xy)[:, :2]
        d = (xy - self.centre[i]) / self.radius[i]
        q = self.p[4 * i:4 * i + 4]
        return xy + q[:2] + np.column_stack([-d[:, 1] * q[2] + d[:, 0] * q[3], d[:, 0] * q[2] + d[:, 1] * q[3]])

    def unmove(self, i, xy):
        x = np.atleast_2d(xy)[:, :2].astype(float)
        y = x.copy()
        for _ in range(6):
            y = y - (self.move(i, y) - x)
        return y

    def scale(self, i):
        return 1 + self.p[4 * i + 3] / self.radius[i]

    def cov(self, i, x):
        B = self.B(i, x)
        k = slice(4 * i, 4 * i + 4)
        return B @ self.C[k, k] @ B.T

    def rel_cov(self, i, j, x):
        if i == j:
            return np.zeros((2, 2))
        Bi, Bj = self.B(i, x), self.B(j, x)
        ki, kj = slice(4 * i, 4 * i + 4), slice(4 * j, 4 * j + 4)
        X = Bi @ self.C[ki, kj] @ Bj.T
        return self.cov(i, x) + self.cov(j, x) - X - X.T


def shared_fit(pa, pb):
    """Photos (rows) on which two models agree up to a similarity, by trimming; False rows are misplaced photos."""
    ok = np.linalg.norm(pb - pa - np.median(pb - pa, 0), axis=1) < 6.0
    for _ in range(6):
        if ok.sum() < 4 or np.ptp(pa[ok], 0).max() < 8.0:
            r = np.linalg.norm(pb - pa - np.median((pb - pa)[ok], 0), axis=1) if ok.any() else np.full(len(pa), 9.0)
            return r < 1.0
        s, R, t = rgo.fit_similarity_2d(pa[ok], pb[ok])
        if not 0.88 < s < 1.13 or abs(R[1, 0]) > 0.12:
            return np.zeros(len(pa), bool)
        r = np.linalg.norm(s * pa @ R.T + t - pb, axis=1)
        ok = r < max(0.25, 3 * float(np.median(r[ok])))
    return ok if np.median(r[ok]) < 0.5 else np.zeros(len(pa), bool)


def camera_ties(models):
    """Photos that COLMAP placed in two models, or that belong to two sections: their positions in both."""
    at = defaultdict(list)
    for mi, m in enumerate(models):
        for i, f in enumerate(m.frames):
            at[f].append((mi, i))
    pairs = defaultdict(list)
    for lst in at.values():
        for x in range(len(lst)):
            for y in range(x + 1, len(lst)):
                (a, i), (b, j) = lst[x], lst[y]
                if np.linalg.norm(models[a].gps[i] - models[b].gps[j]) < 1.0:  # else two photos with one file name
                    pairs[(a, b)].append((models[a].centres[i, :2], models[b].centres[j, :2]))
    ties = []
    for (a, b), lst in pairs.items():
        pa, pb = np.array([p[0] for p in lst]), np.array([p[1] for p in lst])
        k = np.flatnonzero(shared_fit(pa, pb))
        if not len(k):
            continue
        use = k[np.unique(np.linspace(0, len(k) - 1, min(len(k), PHOTO_TIES)).astype(int))]
        for i in use:
            ties.append(dict(kind="photo", a=a, b=b, pa=pa[i], pb=pb[i], sd=SIGMA_PHOTO if len(k) >= 3 else 0.4, n=len(k)))
    return ties


def link_ties(models):
    """Overlap links of align_models.py between two models of a section. The file does not say where the overlap is; it
    is put where the cameras of the two models come closest."""
    ix = {m.key: i for i, m in enumerate(models)}
    out = []
    for a, m in enumerate(models):
        for other, d, score in m.links:
            b = ix[f"{m.section}/{other}"]
            if m.field_good is not None and models[b].field_good is not None:
                continue
            dist, _ = cKDTree(models[b].centres[:, :2]).query(m.centres[:, :2])
            at = m.centres[dist <= dist.min() + 5.0, :2].mean(0)
            # s_a - s_b = d for raw positions, so raw_b - raw_a = d
            out.append(dict(kind="overlap", a=a, b=b, pa=at, pb=models[b].move0(m.move0.inverse(at) + d), sd=SIGMA_LINK / max(score, 0.3) * 0.5, n=1))
    return out


def solve_shifts(models, ties, expected, rounds=12, similarity=True):
    """Adjust all models together, robustly. Unknowns: shift, rotation, scale of every model and the GPS offset g common
    to all. Observations: ties (both models put the point at one place), anchored models (no shift +- SIGMA_ANCHORED),
    the GPS fit of every model (shift0 + shift = g; rotation and scale 0 including those already in the positions; each +- SIGMA_GPS), g = expected."""
    adj = Adjustment(models, similarity)
    M = adj.n
    A, b, sd, robust = [], [], [], []

    def add(blocks, rhs, s, rob):
        row = np.zeros((2, 4 * M + 2))
        for col, blk in blocks:
            row[:, col:col + blk.shape[1]] = blk
        A.append(row); b.append(rhs); sd.append(s); robust.append(rob)
    I = np.eye(2)
    for t in ties:
        add([(4 * t["a"], adj.B(t["a"], t["pa"])), (4 * t["b"], -adj.B(t["b"], t["pb"]))], np.asarray(t["pb"][:2]) - t["pa"][:2], t["sd"], True)
    for i, m in enumerate(models):
        if m.field_good is not None:      # the field has used GPS, patches and links; do not pull against it
            sd_f = SIGMA_FIELD[0 if m.field_good >= 0.5 else 1]
            add([(4 * i, I)], np.zeros(2), sd_f, True)
            add([(4 * i + 2, I)], np.zeros(2), sd_f if similarity else 1e-4, False)
            continue
        if m.anchored >= 3:
            add([(4 * i, I)], np.zeros(2), SIGMA_ANCHORED, True)
        add([(4 * i, I), (4 * M, -I)], -m.shift0, SIGMA_GPS, True)
        already = np.array([m.move0.angle, m.move0.scale - 1]) * adj.radius[i]
        add([(4 * i + 2, I)], -already if similarity else np.zeros(2), SIGMA_GPS if similarity else 1e-4, False)
    add([(4 * M, I)], np.asarray(expected, float), SIGMA_COMMON, False)
    A, b, sd, robust = np.array(A), np.array(b), np.array(sd), np.array(robust)
    w = np.ones(len(A))
    flatA = A.reshape(-1, 4 * M + 2)
    for _ in range(rounds):
        W = np.repeat(w / sd ** 2, 2)
        N = (flatA * W[:, None]).T @ flatA
        x = np.linalg.solve(N, flatA.T @ (W * b.reshape(-1)))
        r = np.linalg.norm((flatA @ x).reshape(-1, 2) - b, axis=1) / sd
        w = np.where(robust, 1 / (1 + (r / 3) ** 2), 1.0)
    adj.p, adj.g, adj.C = x[:4 * M], x[4 * M:], np.linalg.inv(N)
    return adj, w[:len(ties)]


def sign_table(signs_by_model):
    """Flat arrays over all signs of all models."""
    flat = [s for lst in signs_by_model for s in lst]
    return flat, np.array([s.pos[:2] for s in flat]).reshape(-1, 2), np.array([s.model for s in flat], int)


def usable(s: Sign) -> bool:
    """Good enough to tie models: triangulated and seen by at least three rays or tightly."""
    return not s.single and len(s.members) >= 2 and s.cov[0, 0] + s.cov[1, 1] < 2 * 0.35 ** 2


def constellation_ties(models, signs_by_model, adj, skip=frozenset()):
    """Sign pairs between overlapping models that agree on one offset. `skip`: ids of held-out signs."""
    flat, xy, mod = sign_table(signs_by_model)
    use = np.array([k for k, s in enumerate(flat) if usable(s) and id(s) not in skip], int)
    if len(use) < 2:
        return []
    now = np.array([adj.move(m, p)[0] for m, p in zip(mod, xy)])
    cur = now[use]
    cand = defaultdict(list)
    for a, b in cKDTree(cur).query_pairs(SEARCH, output_type="ndarray"):
        i, j = use[a], use[b]
        if mod[i] == mod[j]:
            continue
        if mod[i] > mod[j]:
            i, j = j, i
        if compatible(flat[i], flat[j]):
            cand[(mod[i], mod[j])].append((i, j))
    ties = []
    for (a, b), lst in cand.items():
        D = np.array([now[j] - now[i] for i, j in lst])
        rel = math.sqrt(max(np.trace(adj.rel_cov(a, b, np.mean([now[i] for i, _ in lst], 0))) / 2, 1e-6))
        best, votes = None, []
        for h in D:
            inl = np.flatnonzero(np.linalg.norm(D - h, axis=1) < INLIER)
            inl = one_to_one(lst, D, h, inl)
            # agreement of several signs, minus how unlikely the offset is for these two models
            val = len(inl) - 0.5 * float(h @ h) / (rel ** 2 + 0.3 ** 2) / 4.5
            votes.append((val, len(inl), h, inl))
            if best is None or val > best[0]:
                best = votes[-1]
        val, n, h, inl = best
        rival = max((v[0] for v in votes if np.linalg.norm(v[2] - h) > 2 * INLIER), default=-9.0)
        far = max((np.linalg.norm(xy[lst[p][0]] - xy[lst[q][0]]) for p in inl for q in inl), default=0.0)
        need = 2 if (np.linalg.norm(h) < 2.0 and far > 3.0) or rel < 0.4 else 3   # two signs on one pole are one witness
        if rel < 0.25:
            need = 1
        if n < need or val - rival < 0.7:
            continue
        for k in inl:
            i, j = lst[k]
            A, B = flat[i], flat[j]
            sd = math.sqrt((np.trace(A.cov[:2, :2]) + np.trace(B.cov[:2, :2])) / 2 + 2 * SIGMA_BEND ** 2)
            ties.append(dict(kind="sign", a=a, b=b, sd=sd, n=1, i=i, j=j, pa=A.pos[:2], pb=B.pos[:2]))
    return ties


def one_to_one(lst, D, h, inl):
    out, ui, uj = [], set(), set()
    for k in sorted(inl, key=lambda k: np.linalg.norm(D[k] - h)):
        i, j = lst[k]
        if i in ui or j in uj:
            continue
        ui.add(i); uj.add(j); out.append(k)
    return out


def align(models, signs_by_model, expected, skip=frozenset(), signs=True, similarity=True):
    """Ties and adjustment in rounds: photos and overlaps first, then constellations in a shrinking search."""
    fixed = camera_ties(models) + link_ties(models)
    adj, w = solve_shifts(models, fixed, expected, similarity=similarity)
    ties = fixed
    for _ in range(3 if signs else 0):
        ties = fixed + constellation_ties(models, signs_by_model, adj, skip)
        adj, w = solve_shifts(models, ties, expected, similarity=similarity)
    for tie, wi in zip(ties, w):
        tie["w"] = float(wi)
        tie["resid"] = float(np.linalg.norm(adj.move(tie["a"], tie["pa"]) - adj.move(tie["b"], tie["pb"])))
    return adj, ties


def check_pairs(models, signs_by_model, photos_of):
    """Pairs of signs in two models that are the same sign without knowing any shift: compatible, well placed, the only
    candidate of each other within 5 m. Third entry: share of common photos (0 = the two estimates are independent)."""
    flat, xy, mod = sign_table(signs_by_model)
    use = np.array([k for k, s in enumerate(flat) if usable(s)], int)
    if len(use) < 2:
        return []
    tree = cKDTree(xy[use])
    options = defaultdict(set)
    for a, b in tree.query_pairs(5.0, output_type="ndarray"):
        i, j = use[a], use[b]
        if float(class_match(flat[i].votes, flat[j].votes)[0]) > 0.4 and angdiff(flat[i].facing, flat[j].facing) < math.radians(80):
            options[i].add(j); options[j].add(i)
    out = []
    for i, js in options.items():
        for j in js:
            if i < j and mod[i] != mod[j] and compatible(flat[i], flat[j], 0.7):
                if len([k for k in options[i] if mod[k] in (mod[j], mod[i])]) == 1 and len([k for k in options[j] if mod[k] in (mod[i], mod[j])]) == 1:
                    pi, pj = photos_of(flat[i]), photos_of(flat[j])
                    out.append((i, j, len(pi & pj) / min(len(pi), len(pj))))
    return out


def cross_validate(models, signs_by_model, expected, photos_of, folds=5, seed=0):
    """Residuals of held-out signs: each fold's signs (and all their partners) take no part in the adjustment."""
    flat, xy, mod = sign_table(signs_by_model)
    pairs = check_pairs(models, signs_by_model, photos_of)
    if len(pairs) < folds:
        return dict(n=len(pairs))
    parent = {}

    def root(x):
        while parent.setdefault(x, x) != x:
            x = parent[x]
        return x
    for i, j, _ in pairs:
        parent[root(i)] = root(j)
    roots = sorted({root(i) for i, *_ in pairs})
    fold = dict(zip(roots, np.random.default_rng(seed).permutation(len(roots)) % folds))
    # a held-out sign takes every sign within 5 m with it: a second sign on its pole would give the answer away
    tree = cKDTree(xy)
    dist = defaultdict(list)
    variants = dict(after=dict(), after_shift_only=dict(similarity=False), after_without_sign_ties=dict(signs=False))
    for k in range(folds):
        test = [p for p in pairs if fold[root(p[0])] == k]
        skip = {id(flat[n]) for p in test for i in p[:2] for n in tree.query_ball_point(xy[i], 5.0)}
        dist["before"] += [float(np.linalg.norm(xy[i] - xy[j])) for i, j, _ in test]
        dist["common"] += [c for *_, c in test]
        for name, kw in variants.items():
            adj, _ = align(models, signs_by_model, expected, skip, **kw)
            dist[name] += [float(np.linalg.norm(adj.move(mod[i], xy[i]) - adj.move(mod[j], xy[j]))) for i, j, _ in test]

    def stat(v):
        return dict(median_m=round(float(np.median(v)), 3), p90_m=round(float(np.percentile(v, 90)), 3))
    common = np.array(dist.pop("common"))
    return dict(n=len(pairs), folds=folds, independent_photos=int((common == 0).sum()), common_photo_share_median=round(float(np.median(common)), 2),
                **{k: stat(v) for k, v in dist.items()})


def connected(n, ties):
    parent = list(range(n))

    def root(x):
        while parent[x] != x:
            x = parent[x]
        return x
    for t in ties:
        if t.get("w", 1) > 0.3:
            parent[root(t["a"])] = root(t["b"])
    return [root(i) for i in range(n)]


def merge_signs(models, signs_by_model, adj, box_of):
    """Clusters of flat sign indices that are one physical sign. `box_of(sign)`: photo -> detection id, to see whether
    one photo shows both (then two signs) or both rest on the same box (then certainly one)."""
    flat, xy, mod = sign_table(signs_by_model)
    pos = np.array([adj.move(m, p)[0] for m, p in zip(mod, xy)]).reshape(-1, 2)
    boxes = [box_of(s) for s in flat]
    cand = []
    for i, j in cKDTree(pos).query_pairs(MERGE_MAX * 2.0, output_type="ndarray") if len(flat) > 1 else []:
        if mod[i] == mod[j]:
            continue
        A, B = flat[i], flat[j]
        common = boxes[i].keys() & boxes[j].keys()
        same = sum(boxes[i][k] == boxes[j][k] for k in common)
        if len(common) - same > same:
            continue
        d = pos[i] - pos[j]
        C = A.cov[:2, :2] + B.cov[:2, :2] + adj.rel_cov(mod[i], mod[j], pos[i]) + np.eye(2) * 2 * SIGMA_BEND ** 2
        m2 = float(d @ np.linalg.solve(C, d))
        if same:
            m2 *= 0.1
        elif not compatible(A, B) or (np.linalg.norm(d) > MERGE_MAX and not (A.single or B.single)):
            continue
        if m2 < 9.0:
            cand.append((m2, i, j))
    cluster = {k: {k} for k in range(len(flat))}
    owner = list(range(len(flat)))
    for _, i, j in sorted(cand):
        a, b = owner[i], owner[j]
        if a == b:
            continue
        ca, cb = cluster[a], cluster[b]
        if {mod[k] for k in ca} & {mod[k] for k in cb}:
            continue  # their own model told them apart
        if any(boxes[p][f] != boxes[q][f] for p in ca for q in cb for f in boxes[p].keys() & boxes[q].keys()):
            if not any(boxes[p][f] == boxes[q][f] for p in ca for q in cb for f in boxes[p].keys() & boxes[q].keys()):
                continue
        for k in cb:
            owner[k] = a
        ca |= cb
        del cluster[b]
    return flat, pos, mod, list(cluster.values())


def place_sigma(models, mod, xy):
    """Std (m, per axis) of the place of each estimate against the reference, from the field; NaN for models without one."""
    out = np.full(len(mod), np.nan)
    for m in np.unique(mod) if len(mod) else []:
        if models[m].trusted is not None:
            k = np.flatnonzero(mod == m)
            out[k] = np.where(models[m].trusted(xy[k]), *SIGMA_TRUST)
    return out


def combine(flat, pos, mod, members, adj, place=None):
    """Position of one physical sign from its estimates in several models: weighted by their covariance, where every
    model may be bent by SIGMA_REL; the covariance adds what is unknown about the models as a whole. `place`: see
    place_sigma(); estimates from where the field has evidence then count more, and the total is what the field leaves open."""
    own = {k: np.eye(2) * SIGMA_REL ** 2 for k in members}
    if place is not None and len(members) > 1:
        for k in members:
            own[k] = own[k] + (np.eye(2) * place[k] ** 2 if np.isfinite(place[k]) else adj.cov(mod[k], pos[k]))
    N, b, W = np.zeros((2, 2)), np.zeros(2), {}
    for k in members:
        w = np.linalg.inv(flat[k].cov[:2, :2] + own[k])
        N += w; b += w @ pos[k]; W[k] = np.trace(w)
    rel = np.linalg.inv(N)
    p = rel @ b
    for _ in range(3):  # downweight an estimate that disagrees
        N, b = np.zeros((2, 2)), np.zeros(2)
        for k in members:
            w = np.linalg.inv(flat[k].cov[:2, :2] + own[k])
            r = pos[k] - p
            w = w / (1 + float(r @ w @ r) / 4)
            N += w; b += w @ pos[k]; W[k] = np.trace(w)
        rel = np.linalg.inv(N); p = rel @ b
    tot = sum(W.values())
    if place is not None and len(members) > 1:   # what the estimates themselves leave open, without the place
        rel = sum((W[k] / tot) ** 2 * (flat[k].cov[:2, :2] + np.eye(2) * SIGMA_REL ** 2) for k in members)
    if place is not None and all(np.isfinite(place[k]) for k in members):
        # one reference and one mosaic behind all of them: their errors are taken as fully correlated
        return p, rel, rel + np.eye(2) * sum(W[k] / tot * place[k] for k in members) ** 2, W
    # the models as a whole: their joint covariance at this point, weighted like the estimates
    J = np.zeros((2, len(adj.C)))
    for k in members:
        J[:, 4 * mod[k]:4 * mod[k] + 4] += W[k] / tot * adj.B(mod[k], pos[k])
    return p, rel, rel + J @ adj.C @ J.T, W
