"""Position of one sign from its rays: robust least squares with the apparent size as a weak extra observation."""
from __future__ import annotations

import math

import numpy as np

SIGMA_POSE = 0.04    # std (m) of a camera centre relative to its neighbours in the model, seen across the ray (README-v2)
SIGMA_ANGLE = 0.0015 # rad: box centre and camera rotation (1.3 px of a 5376 px frame)
SIGMA_CORR = 0.05    # part of the pose error the rays of one sign share (m); does not average out
SIZE_DEFAULT, SIZE_SIGMA = 0.62, 0.35  # sign height (m) and its spread (natural log) when the class is not known


def ray_sigma(dist):
    """Std (m) of the distance between a ray and its sign, at range `dist`."""
    return np.sqrt(SIGMA_POSE ** 2 + (SIGMA_ANGLE * np.asarray(dist)) ** 2)


def frames_of(d):
    """Two unit vectors across each ray: horizontal, and the one completing the frame."""
    h = np.maximum(np.hypot(d[:, 0], d[:, 1]), 1e-9)
    e1 = np.column_stack([-d[:, 1] / h, d[:, 0] / h, np.zeros(len(d))])
    return e1, np.cross(d, e1)


def solve_point(c, d, ang_h, box_h, p0, w=None, size=(SIZE_DEFAULT, SIZE_SIGMA), iters=12):
    """Rays c + t d (n, 3) -> dict(pos, cov (3, 3), size, resid_m (n,), weights).

    `w`: extra weight per ray (weak boxes, uncertain class). The size of the sign is a fourth unknown with a prior;
    with rays from several directions it hardly matters, with one ray it sets the distance.
    """
    n = len(c)
    w = np.ones(n) if w is None else np.asarray(w, float)
    e1, e2 = frames_of(d)
    ls0, sls = math.log(size[0]), size[1]
    x = np.r_[p0, ls0]
    lt = np.log(2 * np.tan(np.asarray(ang_h) / 2))
    sh = np.sqrt(0.08 ** 2 + (2.0 / np.maximum(box_h, 4)) ** 2)
    H = np.eye(4)
    for _ in range(iters):
        v = x[:3] - c
        dist = np.maximum(np.linalg.norm(v, axis=1), 0.7)
        s = ray_sigma(dist)
        r1, r2 = (e1 * v).sum(1) / s, (e2 * v).sum(1) / s
        q = (lt + np.log(dist) - x[3]) / sh
        rob = w / (1 + (r1 ** 2 + r2 ** 2) / 6.0)     # Cauchy
        robq = w / (1 + q ** 2 / 4.0)
        J1, J2 = np.column_stack([e1 / s[:, None], np.zeros(n)]), np.column_stack([e2 / s[:, None], np.zeros(n)])
        Jq = np.column_stack([v / (dist ** 2)[:, None], -np.ones(n)]) / sh[:, None]
        H = (J1 * rob[:, None]).T @ J1 + (J2 * rob[:, None]).T @ J2 + (Jq * robq[:, None]).T @ Jq
        g = J1.T @ (rob * r1) + J2.T @ (rob * r2) + Jq.T @ (robq * q)
        H[3, 3] += 1 / sls ** 2
        g[3] += (x[3] - ls0) / sls ** 2
        H[np.arange(3), np.arange(3)] += 1e-6
        step = np.linalg.solve(H, g)
        m = np.linalg.norm(step[:3])
        x = x - step * min(1.0, 3.0 / max(m, 1e-9))
        if m < 1e-3:
            break
    v = x[:3] - c
    dist = np.maximum(np.linalg.norm(v, axis=1), 0.7)
    s = ray_sigma(dist)
    perp = np.hypot((e1 * v).sum(1), (e2 * v).sum(1))
    dof = max(1, 2 * n - 3)
    chi = float((rob * (perp / s) ** 2).sum() / dof)
    cov = np.linalg.inv(H)[:3, :3] * max(1.0, chi) + np.eye(3) * SIGMA_CORR ** 2
    ahead = (d * v).sum(1) > 0
    return dict(pos=x[:3], cov=cov, size=math.exp(x[3]), resid=perp, sig=s, rob=rob, ahead=ahead, chi=chi)


def facing_of(az, ang_h, ang_w, w):
    """Compass-free facing (rad, map azimuth measured from +x) of a flat sign, and its std.

    A sign seen from the side looks narrower by the cosine of the viewing angle. The width/height ratio of the boxes and
    the mean viewing direction together give the direction the face points to; the mean direction alone is biased
    towards the road.
    """
    mean = math.atan2((w * np.sin(az)).sum(), (w * np.cos(az)).sum())
    ratio = np.asarray(ang_w) / np.asarray(ang_h)
    grid = mean + np.radians(np.arange(-80, 81, 4.0))
    a = az[None] - grid[:, None]
    ca = np.cos(a)
    cos = np.maximum(ca, 0.15)
    a0 = ((w * ratio * cos).sum(1) + 0.5) / ((w * cos ** 2).sum(1) + 0.5)
    cost = (w * np.minimum(((ratio - a0[:, None] * cos) / 0.12) ** 2, 9.0)).sum(1)
    cost += (w * 20 * np.clip(0.17 - ca, 0, None)).sum(1)            # nobody sees the face from behind
    cost += ((grid - mean) / math.radians(35)) ** 2
    p = np.exp(-0.5 * (cost - cost.min()))
    off = grid - mean
    m = float((p * off).sum() / p.sum())
    return mean + m, math.sqrt(float((p * (off - m) ** 2).sum() / p.sum()) + math.radians(8) ** 2)
