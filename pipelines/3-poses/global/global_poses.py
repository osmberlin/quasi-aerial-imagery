#!/usr/bin/env python3
"""Camera poses for 360-degree street photos from COLMAP's matches and the photos' GPS, solved for all photos at once.

A stand-in for `colmap pose_prior_mapper`: reads the same database (keypoints, verified two-view geometries, GPS pose
priors) and writes COLMAP models, but places all photos together instead of adding one after the other.

1. Every photo pair with at least --min-inliers verified matches gives a relative rotation and a direction.
2. Rotations and positions of all photos are solved together (robust least squares): pair rotations, pair directions,
   GPS (1.5 m, height nearly free) and the upright camera (17 degrees). Pairs that contradict the result are dropped.
3. Points are triangulated and everything is refined in six rounds of bundle adjustment with GPS priors.
4. Photos that fail a check are dropped (see `check_photos`); the reasons are counted in report.json.
5. Photos that share points, directly or through others, form one model. Each model is turned upright by the roll of its
   photos (see `upright`). --max-images splits models into overlapping parts; every cut is a visible seam in the mosaic.

OUT gets the folders 0, 1, ... (largest first; binary COLMAP models, each with the marker file z_up.json) and report.json.
Coordinates: metres, x east, y north, z up, UTM minus the origin named in z_up.json. OUT appears only when complete.
The camera must be one shared EQUIRECTANGULAR camera; photos without GPS are left out.

Usage: global_poses.py <database.db> <OUT> [--threads 2]
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sqlite3
import sys
import tempfile
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pycolmap
from pyproj import Transformer
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import breadth_first_order, connected_components, minimum_spanning_tree
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

UP_IN_CAMERA = np.array([0.0, -1.0, 0.0])  # COLMAP camera axes: x right, y down, z forward
MARKER = "z_up.json"  # tells 4-ground/render_ground_ortho.py that the z axis is vertical
MIN_COMPONENT = 5     # photos; smaller groups are not reconstructed
MIN_SHARED = 10       # points that two photos of one model must share, directly or through others
# triangulation and bundle adjustment: (largest ray angle error in degrees, largest reprojection error in pixels)
BA_ROUNDS = ((5, 60), (4, 30), (3, 12), (2, 6), (2, 4), (2, 4))

_start = time.time()


def say(*parts) -> None:
    print(f"[{time.time() - _start:.0f}s]", *parts, flush=True)


# ---------------------------------------------------------------- input

@dataclass
class Pairs:
    """Photo pairs as index arrays: photo j sees photo i rotated by rot (cam_j from cam_i) and in direction dirs."""

    i: np.ndarray
    j: np.ndarray
    rot: np.ndarray      # (m, 3, 3)
    dirs: np.ndarray     # (m, 3) unit vector from j to i, in the axes of camera j
    inliers: np.ndarray  # (m,)

    def select(self, keep: np.ndarray) -> "Pairs":
        return Pairs(self.i[keep], self.j[keep], self.rot[keep], self.dirs[keep], self.inliers[keep])


def read_gps(database: Path) -> tuple[dict[int, str], dict[int, np.ndarray], str]:
    """({image id: name}, {image id: (east, north, height)}, CRS) in the UTM zone of the median position."""
    db = sqlite3.connect(f"file:{database}?mode=ro", uri=True)
    names = dict(db.execute("select image_id, name from images"))
    rows = db.execute("select corr_data_id, position, coordinate_system from pose_priors order by corr_data_id").fetchall()
    db.close()
    if not rows:
        sys.exit(f"{database}: no GPS pose priors")
    common = Counter(r[2] for r in rows).most_common(1)[0][0]  # EXIF can give priors in two coordinate systems
    lat_lon_h = {i: np.frombuffer(p, "f8") for i, p, system in rows if system == common and i in names}
    lat_lon_h = {i: p for i, p in lat_lon_h.items() if np.isfinite(p).all()}
    crs = f"EPSG:{25800 + int((np.median([p[1] for p in lat_lon_h.values()]) + 180) // 6) + 1}"
    to = Transformer.from_crs(4326, crs, always_xy=True)
    return names, {i: np.array([*to.transform(p[1], p[0]), p[2]]) for i, p in lat_lon_h.items()}, crs


def name_order(names: dict[int, str], ids: np.ndarray) -> np.ndarray:
    """Position of each photo in the alphabetical order of all names, which is the order of the ride."""
    place = {i: k for k, i in enumerate(sorted(names, key=names.__getitem__))}
    return np.array([place[int(i)] for i in ids])


def read_pairs(db: pycolmap.Database, with_gps: set[int], min_inliers: int) -> tuple[np.ndarray, Pairs]:
    """The image ids that occur in usable pairs, and those pairs."""
    cameras = db.read_all_cameras()
    if len(cameras) != 1 or cameras[0].model.name != "EQUIRECTANGULAR":
        sys.exit(f"expected one shared EQUIRECTANGULAR camera, got {[c.model.name for c in cameras]}")
    keypoints: dict[int, np.ndarray] = {}

    def points(image_id: int) -> np.ndarray:
        if image_id not in keypoints:
            keypoints[image_id] = np.asarray(db.read_keypoints(image_id))[:, :2].astype(float)
        return keypoints[image_id]

    rows = []
    pair_ids, geometries = db.read_two_view_geometries()
    for pair_id, g in zip(pair_ids, geometries):
        a, b = pycolmap.pair_id_to_image_pair(pair_id)
        if len(g.inlier_matches) < min_inliers or a not in with_gps or b not in with_gps:
            continue
        # the matcher stores the matrix but not always the pose
        if g.cam2_from_cam1 is None and not pycolmap.estimate_two_view_geometry_pose(cameras[0], points(a), cameras[0], points(b), g):
            continue
        t = np.array(g.cam2_from_cam1.translation)
        if np.linalg.norm(t) > 1e-9:
            rows.append((a, b, g.cam2_from_cam1.rotation.matrix(), t / np.linalg.norm(t), len(g.inlier_matches)))
    if not rows:
        return np.zeros(0, int), Pairs(np.zeros(0, int), np.zeros(0, int), np.zeros((0, 3, 3)), np.zeros((0, 3)), np.zeros(0))
    ids = np.array(sorted({x for r in rows for x in r[:2]}))
    index = {int(k): n for n, k in enumerate(ids)}
    return ids, Pairs(np.array([index[r[0]] for r in rows]), np.array([index[r[1]] for r in rows]),
                      np.array([r[2] for r in rows]), np.array([r[3] for r in rows]), np.array([r[4] for r in rows], float))


# ---------------------------------------------------------------- rotations and positions

def apply(mats: np.ndarray, vecs: np.ndarray) -> np.ndarray:
    return np.einsum("kab,kb->ka", mats, vecs)


def cross_matrix(v: np.ndarray) -> np.ndarray:
    z = np.zeros(len(v))
    return np.array([[z, -v[:, 2], v[:, 1]], [v[:, 2], z, -v[:, 0]], [-v[:, 1], v[:, 0], z]]).transpose(2, 0, 1)


def rotation_error(p: Pairs, world: np.ndarray) -> np.ndarray:
    """Rotation vector (world axes) by which each pair disagrees with the photo rotations `world` (world from camera)."""
    return Rotation.from_matrix(np.einsum("kab,kbc,kdc->kad", world[p.j], p.rot, world[p.i])).as_rotvec()


def components(n: int, i: np.ndarray, j: np.ndarray) -> np.ndarray:
    return connected_components(coo_matrix((np.ones(len(i)), (i, j)), (n, n)), directed=False)[1]


def initial_rotations(p: Pairs, gps: np.ndarray) -> np.ndarray:
    """World-from-camera rotations: chained along the strongest pairs, then each group turned to GPS and upright."""
    n = len(gps)
    world = np.tile(np.eye(3), (n, 1, 1))
    tree = minimum_spanning_tree(coo_matrix((1 / p.inliers, (p.i, p.j)), (n, n)).tocsr())
    edge = {(a, b): k for k, (a, b) in enumerate(zip(p.i.tolist(), p.j.tolist()))}
    group = components(n, p.i, p.j)
    for c in range(group.max() + 1):
        members = np.flatnonzero(group == c)
        order, parent = breadth_first_order(tree, members[0], directed=False)
        for v in order[1:].tolist():
            u = int(parent[v])
            world[v] = world[u] @ (p.rot[edge[u, v]].T if (u, v) in edge else p.rot[edge[v, u]])
        far = np.flatnonzero((group[p.i] == c) & (np.hypot(*(gps[p.i] - gps[p.j])[:, :2].T) > 6))
        if len(far) < 3:
            continue
        d = gps[p.i[far]] - gps[p.j[far]]
        d[:, 2] = 0
        d /= np.linalg.norm(d, axis=1)[:, None]
        u = apply(world[p.j[far]], p.dirs[far])
        # on a straight street the directions leave the turn about the street open; the upright camera fixes it
        upright = 0.3 * len(far) / len(members) * np.outer([0, 0, 1], (world[members] @ UP_IN_CAMERA).sum(0))
        weight = np.ones(len(far))
        for _ in range(20):
            left, _, right = np.linalg.svd((weight[:, None, None] * np.einsum("ka,kb->kab", d, u)).sum(0) + upright)
            turn = left @ np.diag([1, 1, np.linalg.det(left @ right)]) @ right
            weight = 1 / (1 + (np.linalg.norm(u @ turn.T - d, axis=1) / 0.3) ** 2)
        world[members] = turn @ world[members]
    return world


def refine(p: Pairs, world: np.ndarray, pos: np.ndarray, gps: np.ndarray, rounds: int, *, move: bool,
           sd_rot: float, sd_dir: float, sd_gps: float = 1.5) -> tuple[np.ndarray, np.ndarray]:
    """Gauss-Newton steps on the rotations and, with `move`, the positions. All residuals are weighted robustly.

    Unknowns: a small turn per photo (world axes), then a shift per photo. sd_*: expected errors in radians and metres.
    """
    n, m, eye = len(world), len(p.i), np.eye(3)[None]
    photos, strength = np.arange(n), np.minimum(p.inliers, 100) / 30
    size = 6 * n if move else 3 * n

    def robust(size_over_sd):
        return 1 / np.sqrt(1 + size_over_sd ** 2)

    for _ in range(rounds):
        rows, cols, vals, rhs = [], [], [], []
        filled = 0

        def add(unknown, blocks):  # 3x3 blocks in the rows of the current residuals
            k = len(unknown)
            blocks = np.broadcast_to(blocks, (k, 3, 3))
            rows.append(np.broadcast_to(filled + 3 * np.arange(k)[:, None, None] + np.arange(3)[None, :, None], (k, 3, 3)).ravel())
            cols.append(np.broadcast_to(3 * unknown[:, None, None] + np.arange(3)[None, None, :], (k, 3, 3)).ravel())
            vals.append(blocks.ravel())

        # pair rotations
        err = rotation_error(p, world)
        w = (np.sqrt(strength) / sd_rot * robust(np.linalg.norm(err, axis=1) / sd_rot / 2))[:, None]
        add(p.j, w[:, :, None] * eye)
        add(p.i, -w[:, :, None] * eye)
        rhs.append((-w * err).ravel())
        filled += 3 * m

        # pair directions; below 3 m distance a direction says little
        seen = apply(world[p.j], p.dirs)
        gap = pos[p.i] - pos[p.j]
        dist = np.linalg.norm(gap, axis=1)
        length = np.maximum(dist, 3.0)
        err = gap / length[:, None] - seen * np.minimum(dist / length, 1)[:, None]
        w = np.sqrt(strength) / sd_dir * robust(np.linalg.norm(err, axis=1) / sd_dir / 2) * np.clip(dist / 3, 0.1, 1)
        add(p.j, w[:, None, None] * cross_matrix(seen))
        if move:
            across = (eye - np.einsum("ka,kb->kab", seen, seen)) / length[:, None, None]
            add(n + p.i, w[:, None, None] * across)
            add(n + p.j, -w[:, None, None] * across)
            along = np.einsum("ka,ka->k", err, seen) * (np.einsum("ka,ka->k", gap, seen) > 0)
            err = err - along[:, None] * seen
        rhs.append((-w[:, None] * err).ravel())
        filled += 3 * m

        # upright cameras
        up = world @ UP_IN_CAMERA
        add(photos, -cross_matrix(up) / 0.3)
        rhs.append((-(up - [0, 0, 1.0]) / 0.3).ravel())
        filled += 3 * n

        if move:  # GPS; its height is good to tens of metres only
            err = pos - gps
            w = robust(np.hypot(err[:, 0], err[:, 1]) / sd_gps / 3)[:, None] / np.array([sd_gps, sd_gps, 30.0])
            add(n + photos, w[:, :, None] * eye)
            rhs.append((-w * err).ravel())
            filled += 3 * n

        jac = coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), (filled, size)).tocsc()
        damping = coo_matrix((np.full(size, 1e-6), (np.arange(size), np.arange(size)))).tocsc()
        step = spsolve(jac.T @ jac + damping, jac.T @ np.concatenate(rhs))
        turn = step[:3 * n].reshape(-1, 3)
        turn *= np.minimum(1, 0.5 / np.maximum(np.linalg.norm(turn, axis=1), 1e-9))[:, None]
        world = Rotation.from_rotvec(turn).as_matrix() @ world
        if move:
            pos = pos + np.clip(step[3 * n:].reshape(-1, 3), -5, 5)
    return world, pos


def pair_errors(p: Pairs, world: np.ndarray, pos: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per pair: rotation error (degrees), direction error (degrees), distance of the two photos (metres)."""
    gap = pos[p.i] - pos[p.j]
    dist = np.linalg.norm(gap, axis=1)
    cos = np.einsum("ka,ka->k", gap, apply(world[p.j], p.dirs)) / np.maximum(dist, 1e-6)
    return np.degrees(np.linalg.norm(rotation_error(p, world), axis=1)), np.degrees(np.arccos(np.clip(cos, -1, 1))), dist


def collapsed(i: np.ndarray, j: np.ndarray, pos: np.ndarray, gps: np.ndarray, rank: np.ndarray) -> np.ndarray:
    """Which photo pairs (i, j) of one ride lie on one spot although GPS moved on by more than 6 m.

    Repeating facades (the grid of a car park) match one period further, which looks like standing still. Only photos up to
    three places apart in the order of the names (`rank`) are judged: they share their GPS error, two rides do not.
    """
    moved = np.hypot(*(gps[i] - gps[j])[:, :2].T)
    return (np.abs(rank[i] - rank[j]) <= 3) & (moved > 6) & (np.linalg.norm(pos[i] - pos[j], axis=1) < 0.3 * moved)


def solve_poses(p: Pairs, gps: np.ndarray, rank: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """World-from-camera rotations, positions, and which pairs agree with them. gps is relative to a local origin.

    rank: position of each photo in the order of the names, that is, of the ride.
    """
    world, pos = initial_rotations(p, gps), gps * [1.0, 1.0, 0.0]
    world, pos = refine(p, world, pos, gps, 30, move=False, sd_rot=0.05, sd_dir=0.3)
    world, pos = refine(p, world, pos, gps, 40, move=True, sd_rot=0.03, sd_dir=0.1)
    for max_rot, max_dir in ((15, 30), (8, 15), (5, 10)):
        rot, direction, dist = pair_errors(p, world, pos)
        good = (rot < max_rot) & ((direction < max_dir) | (dist < 3))
        world, pos = refine(p.select(good), world, pos, gps, 20, move=True, sd_rot=0.02, sd_dir=0.05)
    false = collapsed(p.i, p.j, pos, gps, rank)
    if false.any():
        say(f"{(false & good).sum()} pairs of successive photos matched a repeating pattern, solving without them")
        for _ in range(2):
            rot, direction, dist = pair_errors(p, world, pos)
            good = (rot < 5) & ((direction < 10) | (dist < 3)) & ~false
            world, pos = refine(p.select(good), world, pos, gps, 20, move=True, sd_rot=0.02, sd_dir=0.05)
    rot, direction, dist = pair_errors(p, world, pos)
    far = good & (dist > 4)
    say(f"pairs that agree: {good.sum()} of {len(good)}; median error {np.median(rot[good]):.2f} deg rotation, "
        f"{np.median(direction[far]) if far.any() else 0:.2f} deg direction; "
        f"GPS distance median {np.median(np.hypot(*(pos - gps)[:, :2].T)):.2f} m")
    return world, pos, good


# ---------------------------------------------------------------- points and bundle adjustment

def prior_bundle_adjustment(rec: pycolmap.Reconstruction, priors: list, loss_px: float, threads: int) -> None:
    o = pycolmap.BundleAdjustmentOptions()
    o.refine_focal_length = o.refine_extra_params = o.print_summary = False
    o.ceres.solver_options.num_threads = threads
    o.ceres.solver_options.max_num_iterations = 60
    o.ceres.solver_options.function_tolerance = 1e-5
    o.ceres.loss_function_type = pycolmap.LossFunctionType.CAUCHY
    o.ceres.loss_function_scale = loss_px
    config = pycolmap.BundleAdjustmentConfig()
    for i in rec.reg_image_ids():
        config.add_image(i)
    pycolmap.create_pose_prior_bundle_adjuster(o, pycolmap.PosePriorBundleAdjustmentOptions(), config, priors, rec).solve()


def reconstruct(db: pycolmap.Database, poses: dict[int, tuple[np.ndarray, np.ndarray]], gps: dict[int, np.ndarray],
                min_inliers: int, threads: int) -> pycolmap.Reconstruction:
    """Triangulate and refine the photos in `poses` ({image id: (world-from-camera rotation, position)})."""
    cache = pycolmap.DatabaseCache.create(db, pycolmap.DatabaseCacheOptions(min_num_matches=min_inliers))
    rec = pycolmap.Reconstruction()
    rec.load(cache)
    priors = []
    for i, (world, pos) in poses.items():
        image = rec.image(i)
        rec.frame(image.frame_id).set_cam_from_world(image.camera_id, pycolmap.Rigid3d(pycolmap.Rotation3d(world.T), -world.T @ pos))
        rec.register_frame(image.frame_id)
        prior = pycolmap.PosePrior()
        prior.corr_data_id = image.data_id
        prior.position = gps[i]
        prior.position_covariance = np.diag([1.0, 1.0, 200.0 ** 2])
        prior.coordinate_system = pycolmap.PosePriorCoordinateSystem.CARTESIAN
        priors.append(prior)
    mapper = pycolmap.IncrementalMapper(cache)
    mapper.begin_reconstruction(rec)
    for k, (angle, pixels) in enumerate(BA_ROUNDS):
        o = pycolmap.IncrementalTriangulatorOptions()
        o.create_max_angle_error = o.continue_max_angle_error = angle
        o.re_max_angle_error = max(angle, 5)
        o.re_max_trials = 9
        o.merge_max_reproj_error = o.complete_max_reproj_error = pixels
        o.ignore_two_view_tracks = False
        for i in rec.reg_image_ids():
            mapper.triangulate_image(o, i)
        mapper.complete_and_merge_tracks(o)
        mapper.retriangulate(o)
        prior_bundle_adjustment(rec, priors, max(pixels / 4, 1), threads)
        limits = pycolmap.IncrementalMapperOptions()
        limits.filter_max_reproj_error = pixels
        mapper.filter_points(limits)
        mapper.clear_modified_points3D()
        say(f"round {k + 1}: {rec.num_points3D()} points, reprojection error {rec.compute_mean_reprojection_error():.2f} px")
    mapper.end_reconstruction(False)
    return rec


def upright(world: np.ndarray, sd_roll: float = 2.0, sd_mount: float = 0.5, sd_now: float = 1.5) -> tuple[np.ndarray, float]:
    """(rotation that makes z vertical, its size in degrees) for one model, from the photos' roll.

    Bundle adjustment holds the vertical only by the GPS heights, which is not enough for short models. The rider's
    head nods by 10 to 15 degrees but hardly rolls (about 1 degree), so the camera's right axis is horizontal up to one
    common mount angle. That fixes the tilt across the riding direction, the one that shifts the ground beside the track; the
    tilt along a straight street stays near its present value. sd_*: expected errors in degrees.
    """
    right = world[:, :, 0]
    a, b = np.c_[right[:, :2], -np.ones(len(right))], -right[:, 2]
    prior = np.diag(1 / np.radians([sd_now, sd_now, sd_mount]))
    w = np.ones(len(right))
    for _ in range(30):
        x = np.linalg.lstsq(np.r_[a * (w / np.radians(sd_roll))[:, None], prior], np.r_[b * w / np.radians(sd_roll), np.zeros(3)], rcond=None)[0]
        w = 1 / np.sqrt(1 + ((a @ x - b) / np.radians(sd_roll) / 2) ** 2)
    up = np.array([x[0], x[1], 1.0]) / np.sqrt(1 + x[0] ** 2 + x[1] ** 2)
    turn = Rotation.align_vectors([[0, 0, 1.0]], [up])[0]
    return turn.as_matrix(), float(np.degrees(turn.magnitude()))


# ---------------------------------------------------------------- checks

def check_photos(centres: np.ndarray, up: np.ndarray, points: np.ndarray, gps: np.ndarray, rank: np.ndarray, *, min_points: int,
                 max_gps: float, max_tilt: float, max_step: float) -> dict[str, np.ndarray]:
    """{reason: photos that fail}. A wrong pose smears its photo over the neighbours, a missing photo costs little.

    few points:    fewer than min_points triangulated points hold the photo.
    far from GPS:  more than max_gps metres (horizontal) from its own GPS position, after removing the median offset of
                   the photos within 30 m, which GPS errors share.
    tilted:        the camera's up axis is more than max_tilt degrees off vertical.
    collapsed:     on one spot with a neighbour of the same ride although GPS moved on (see `collapsed`); of such photos the
                   ones farthest from GPS go until no pair is left.
    height:        more than max_step metres above or below what the photos within 10 m have (median, at least 3).
    """
    offset = (centres - gps)[:, :2]
    far, step = np.zeros(len(centres), bool), np.zeros(len(centres), bool)
    tree = cKDTree(gps[:, :2])
    for k, near in enumerate(tree.query_ball_point(gps[:, :2], 30)):
        common = np.median(offset[near], axis=0) if len(near) >= 5 else np.zeros(2)
        far[k] = min(np.hypot(*(offset[k] - common)), np.hypot(*offset[k])) > max_gps
    tree = cKDTree(centres[:, :2])
    for k, near in enumerate(tree.query_ball_point(centres[:, :2], 10)):
        if len(near) >= 4:
            step[k] = abs(centres[k, 2] - np.median(centres[near, 2])) > max_step
    order = np.argsort(rank)
    i, j = np.concatenate([np.c_[order[:-k], order[k:]] for k in (1, 2, 3) if len(order) > k] or [np.zeros((0, 2), int)]).T
    clash = collapsed(i, j, centres, gps, rank)
    i, j, one_spot = i[clash], j[clash], np.zeros(len(centres), bool)
    away = np.hypot(offset[:, 0], offset[:, 1])
    while len(i):
        worst = max(np.r_[i, j].tolist(), key=lambda k: away[k])
        one_spot[worst] = True
        left = (i != worst) & (j != worst)
        i, j = i[left], j[left]
    return {"few points": points < min_points, "collapsed": one_spot, "far from GPS": far,
            "tilted": up[:, 2] < np.cos(np.radians(max_tilt)), "height": step}


# ---------------------------------------------------------------- split into models

def plane_rms(centres: np.ndarray) -> float:
    a = np.c_[centres[:, :2] - centres[:, :2].mean(0), np.ones(len(centres))]
    return float(np.std(centres[:, 2] - a @ np.linalg.lstsq(a, centres[:, 2], rcond=None)[0]))


def plane_tilt(centres: np.ndarray) -> float:
    """Angle (degrees) between the normal of the plane through the centres and z; large on straight streets."""
    return float(np.degrees(np.arccos(min(1, abs(np.linalg.svd(centres - centres.mean(0), full_matrices=False)[2][2, 2])))))


def shared_points(rec: pycolmap.Reconstruction, index: dict[int, int]) -> np.ndarray:
    """Photo pairs (indices) that share at least MIN_SHARED points."""
    count: Counter = Counter()
    for point in rec.points3D.values():
        seen = sorted({index[e.image_id] for e in point.track.elements if e.image_id in index})
        count.update((a, b) for k, a in enumerate(seen) for b in seen[k + 1:])
    return np.array(sorted(pair for pair, v in count.items() if v >= MIN_SHARED), int).reshape(-1, 2)


def groups(members: np.ndarray, links: np.ndarray, n: int) -> list[np.ndarray]:
    """The connected groups among `members`, photos linked by shared points."""
    inside = np.zeros(n, bool)
    inside[members] = True
    e = links[inside[links[:, 0]] & inside[links[:, 1]]]
    label = components(n, e[:, 0], e[:, 1])[members]
    return [members[label == c] for c in np.unique(label)]


def split(members: np.ndarray, centres: np.ndarray, links: np.ndarray, max_images: int, max_rms: float,
          min_model: int) -> list[np.ndarray]:
    """Cut a group in two, again and again, until each part is small enough and near one plane.

    A cut is a line across the map; photos within 4 m of it go to both sides. The best cut loses few photos (groups below
    min_model; at most a tenth), shares few, and leaves near-level parts. A group that no cut improves stays whole.
    """
    c = centres[members]
    if len(members) < 2 * min_model or (len(members) <= max_images and plane_rms(c) <= max_rms):
        return [members]
    best = None
    for angle in np.arange(0, np.pi, np.pi / 8):
        x = c[:, :2] @ [np.cos(angle), np.sin(angle)]
        for quantile in (0.3, 0.4, 0.5, 0.6, 0.7):
            cut = np.quantile(x, quantile)
            parts = [g for side in (members[x < cut + 4], members[x > cut - 4]) for g in groups(side, links, len(centres))]
            parts = [g for g in parts if len(g) >= min_model]
            if not parts or max(map(len, parts)) > 0.85 * len(members):
                continue
            lost = len(members) - len(np.unique(np.concatenate(parts)))
            if lost > 0.1 * len(members):
                continue
            score = (lost + 0.2 * (sum(map(len, parts)) - len(members)) + 3 * len(parts)
                     + 20 * np.mean([plane_rms(centres[g]) for g in parts]) + 30 * sum(plane_tilt(centres[g]) > 12 for g in parts))
            if best is None or score < best[0]:
                best = (score, parts)
    if best is None:
        return [members]
    return [g for part in best[1] for g in split(part, centres, links, max_images, max_rms, min_model)]


# ---------------------------------------------------------------- output

def write_models(rec_dir: Path, out: Path, models: list[np.ndarray], ids: np.ndarray, marker: dict) -> list[float]:
    """One upright COLMAP model per group, each read afresh from rec_dir, so that only one copy is in memory.

    Returns the angles (degrees) by which the models were turned upright, each about the middle of its photos.
    """
    turned = []
    for k, members in enumerate(models):
        rec = pycolmap.Reconstruction(str(rec_dir))
        keep = set(ids[members].tolist())
        for i in list(rec.reg_image_ids()):
            if i not in keep:
                rec.deregister_frame(rec.image(i).frame_id)
        images = [rec.image(int(i)) for i in ids[members]]
        turn, angle = upright(np.array([im.cam_from_world().rotation.matrix().T for im in images]))
        middle = np.mean([im.projection_center() for im in images], axis=0)
        rec.transform(pycolmap.Sim3d(1.0, pycolmap.Rotation3d(turn), middle - turn @ middle))
        turned.append(round(angle, 2))
        (out / str(k)).mkdir()
        rec.write(str(out / str(k)))
        (out / str(k) / MARKER).write_text(json.dumps(marker) + "\n")
    return turned


def publish(new: Path, out: Path, tmp: Path) -> None:
    """Move the finished folder `new` to `out`; what was there goes to tmp, or back if the move fails."""
    if out.exists():
        out.rename(tmp / "old")
    try:
        new.rename(out)
    except OSError:
        if (tmp / "old").exists():
            (tmp / "old").rename(out)
        raise


def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("database", type=Path, help="COLMAP database with matches and GPS pose priors (not changed)")
    ap.add_argument("out", type=Path, help="folder for the models; must not exist or be empty, see --overwrite")
    ap.add_argument("--overwrite", action="store_true", help="replace OUT once the new models are complete")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--min-inliers", type=int, default=15, help="verified matches that a photo pair needs")
    ap.add_argument("--max-images", type=int, default=0, help="split models with more photos (0: never split)")
    ap.add_argument("--max-plane-rms", type=float, default=1.0, help="metres; with --max-images: also split models whose cameras leave one plane by more")
    ap.add_argument("--min-model", type=int, default=20, help="photos; splitting does not make smaller models")
    ap.add_argument("--min-points", type=int, default=15, help="drop photos with fewer triangulated points")
    ap.add_argument("--max-gps", type=float, default=10.0, help="metres; drop photos farther from their GPS position")
    ap.add_argument("--max-tilt", type=float, default=45.0, help="degrees; drop photos whose up axis is farther off vertical")
    ap.add_argument("--max-step", type=float, default=2.0, help="metres; drop photos this far above or below their neighbours")
    return ap.parse_args(argv)


def choose_models(rec: pycolmap.Reconstruction, names: dict[int, str], local_gps: dict[int, np.ndarray],
                  args: argparse.Namespace) -> tuple[np.ndarray, list[np.ndarray], dict]:
    """(image ids that pass the checks, the models as index arrays into them, entries for the report)."""
    reg = np.array(sorted(rec.reg_image_ids()))
    images = [rec.image(int(i)) for i in reg]
    centres = np.array([im.projection_center() for im in images])
    up = np.array([im.cam_from_world().rotation.matrix().T @ UP_IN_CAMERA for im in images])
    target = np.array([local_gps[int(i)] for i in reg])
    failed = check_photos(centres, up, np.array([im.num_points3D for im in images]), target, name_order(names, reg), min_points=args.min_points,
                          max_gps=args.max_gps, max_tilt=args.max_tilt, max_step=args.max_step)
    keep = ~np.any(list(failed.values()), axis=0)
    say("dropped photos:", {k: int(v.sum()) for k, v in failed.items()})
    ids, centres = reg[keep], centres[keep]
    links = shared_points(rec, {int(i): k for k, i in enumerate(ids)})
    models = []
    for g in groups(np.arange(len(ids)), links, len(ids)):
        if len(g) >= MIN_COMPONENT:
            models += split(g, centres, links, args.max_images, args.max_plane_rms, args.min_model) if args.max_images else [g]
    models.sort(key=lambda g: (-len(g), g[0]))
    large = [m for m in models if len(m) >= args.min_model]
    details = {
        "photos_placed": len(ids), f"photos_in_models_of_{args.min_model}": len(set().union(*(m.tolist() for m in large))),
        "dropped": {k: sorted(names[int(i)] for i in reg[v]) for k, v in failed.items()},
        "models": [{"photos": len(m), "plane_rms_m": round(plane_rms(centres[m]), 2), "plane_tilt_deg": round(plane_tilt(centres[m]), 1)}
                   for m in models],
    }
    if len(ids):
        spread = [50, 90, 100]
        details["gps_distance_m_p50_p90_max"] = np.percentile(np.hypot(*(centres - target[keep])[:, :2].T), spread).round(2).tolist()
        details["camera_tilt_deg_p50_p90_max"] = np.percentile(np.degrees(np.arccos(np.clip(up[keep][:, 2], -1, 1))), spread).round(1).tolist()
    return ids, models, details


def main(argv=None) -> int:
    args = parse_args(argv)
    out = args.out.absolute()
    if not args.database.is_file():
        sys.exit(f"no database {args.database}")
    if out.exists() and any(out.iterdir()) and not args.overwrite:
        sys.exit(f"{out} is not empty (--overwrite replaces it)")
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ.setdefault(name, str(args.threads))
    pycolmap.set_random_seed(0)
    pycolmap.logging.minloglevel = 1

    names, gps_all, crs = read_gps(args.database)
    db = pycolmap.Database.open(str(args.database))
    ids, pairs = read_pairs(db, set(gps_all), args.min_inliers)
    say(f"{len(names)} photos, {len(ids)} in {len(pairs.i)} usable pairs")
    report = {"photos": len(names), "photos_with_usable_pairs": len(ids), "photos_placed": 0,
              f"photos_in_models_of_{args.min_model}": 0, "models": []}
    placed, origin = np.zeros(0, int), np.zeros(3)
    if len(ids):
        gps = np.array([gps_all[i] for i in ids.tolist()])
        origin = np.median(gps, axis=0)
        gps -= origin
        world, pos, good = solve_poses(pairs, gps, name_order(names, ids))
        label = components(len(ids), pairs.i[good], pairs.j[good])
        placed = np.flatnonzero(np.bincount(label)[label] >= MIN_COMPONENT)

    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=f".{out.name}.", dir=out.parent))
    try:
        (tmp / "all").mkdir()
        (tmp / "new").mkdir()
        if len(placed):
            local_gps = {int(ids[k]): gps[k] for k in placed}
            rec = reconstruct(db, {int(ids[k]): (world[k], pos[k]) for k in placed}, local_gps, args.min_inliers, args.threads)
            ids_kept, models, details = choose_models(rec, names, local_gps, args)
            report |= details
            rec.write(str(tmp / "all"))
            del rec
            turned = write_models(tmp / "all", tmp / "new", models, ids_kept, {"crs": crs, "origin": [round(float(x), 3) for x in origin]})
            for m, angle in zip(report["models"], turned):
                m["turned_upright_deg"] = angle
        else:
            say("no group of photos hangs together: no models")
        db.close()
        report |= {"options": {k: v for k, v in vars(args).items() if k not in ("database", "out", "overwrite")}, "pycolmap": pycolmap.__version__}
        (tmp / "new/report.json").write_text(json.dumps(report, indent=1) + "\n")
        publish(tmp / "new", out, tmp)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    say(f"{report[f'photos_in_models_of_{args.min_model}']} of {len(names)} photos in models of {args.min_model} or more:",
        *(f"{m['photos']} ({m['plane_rms_m']} m)" for m in report["models"] if m["photos"] >= args.min_model))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
