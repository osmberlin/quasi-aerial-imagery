"""Camera poses of all COLMAP models of a survey in map coordinates, with a small on-disk cache.

A model is levelled and fitted to GPS exactly as locate_signs.py / render_ground_ortho.py do it, then moved by its
placement in aligned/shifts.json (shift, or shift + rotation + scale, and the field if there is one). images.txt is up to 50 MB per model and lies on a slow disk; only the pose lines are
needed, so they are kept in one .npz per model (key: path, size and mtime of images.txt).
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from pyproj import Transformer

PIPE = Path(__file__).resolve().parents[2]
sys.path[:0] = [p for p in (str(PIPE / "4-ground"), str(PIPE)) if p not in sys.path]
import render_ground_ortho as rgo  # noqa: E402
from common.crs import resolve_crs  # noqa: E402
from common.moves import ModelMove  # noqa: E402

MIN_IMAGES = 20     # smaller models are not rendered either


@dataclass
class Model:
    section: str
    name: str                 # "m<k>" as in shifts.json
    frames: list[str]         # file stems
    centres: np.ndarray       # (n, 3) x, y in the CRS (shifted), z relative, metres
    rots: np.ndarray          # (n, 3, 3) camera ray -> map direction
    shift0: np.ndarray        # displacement of the model's middle already in `centres`
    anchored: int             # number of DOP20 marking patches behind shift0
    gps_resid_m: float
    misplaced: list = field(default_factory=list)  # frames left out, see misplaced()
    gps: np.ndarray = None    # (n, 2) GPS position in the CRS: tells two photos with the same file name apart
    times: np.ndarray = None  # (n,) capture time (s), for telling two passes apart
    links: list = field(default_factory=list)  # overlap links of align_models.py: (other name, s_self - s_other, score)
    index: dict = field(default_factory=dict)
    move0: ModelMove = None   # placement already in `centres` and `rots`; default: shift0 only
    field_good: float = None  # share of the ground on which the field has evidence of its own; None: no field
    trusted: object = None    # FieldTrust of that field
    dead: dict = field(default_factory=dict)   # frame -> unit vector (map) into the half that a dead lens left black

    @property
    def key(self) -> str:
        return f"{self.section}/{self.name}"

    def __post_init__(self):
        self.index = {f: i for i, f in enumerate(self.frames)}
        if self.move0 is None:
            self.move0 = ModelMove(self.shift0)


def blind(axis, v, margin=math.sin(math.radians(10))):
    """Does `v` (camera to sign) point into the black half? `axis`: see Model.dead; zero for a good photo. The edge of the
    good half is dark too (see common/dead_lens.py)."""
    v = np.asarray(v, float)
    return np.any(axis, axis=-1) & ((v * axis).sum(-1) > -margin * np.linalg.norm(v, axis=-1))


class FieldTrust:
    """Lookup in the `good` grid of a field: does it have evidence of its own at xy (nearest grid point)? Outside: no."""

    def __init__(self, entry: dict):
        self.good = np.asarray(entry["good"]).astype(bool)
        self.origin, self.step = np.asarray(entry["origin"], float), float(entry["step"])

    def __call__(self, xy):
        k = np.rint((np.atleast_2d(xy)[:, :2] - self.origin) / self.step).astype(int)
        ok = ((k >= 0) & (k < np.array(self.good.shape[::-1]))).all(1)
        out = np.zeros(len(k), bool)
        out[ok] = self.good[k[ok, 1], k[ok, 0]]
        return out


def erp_dirs(conv: str, uv: np.ndarray, w: int, h: int) -> np.ndarray:
    """ERP pixels (n, 2) -> unit rays in the camera frame."""
    lo, la = (uv[:, 0] / w - 0.5) * 2 * np.pi, (uv[:, 1] / h - 0.5) * np.pi
    sy = -1.0 if "y-up" in conv else 1.0
    sz = -1.0 if "z-backward" in conv else 1.0
    return np.stack([np.cos(la) * np.sin(lo), sy * np.sin(la), sz * np.cos(la) * np.cos(lo)], 1)


def read_poses(txt: Path):
    """names, rotations, translations of images.txt, plus the ERP convention (from the first ten images)."""
    names, rots, ts, first = [], [], [], {}
    with open(txt / "images.txt") as fh:
        while True:
            head = fh.readline()
            if not head:
                break
            if head.startswith("#"):
                continue
            obs = fh.readline()
            p = head.split()
            if len(p) < 10:
                continue
            rot, t = rgo.quat_to_rot(*map(float, p[1:5])), np.array(list(map(float, p[5:8])))
            names.append(p[9]); rots.append(rot); ts.append(t)
            if len(first) < 10:
                o = np.array(obs.split(), float).reshape(-1, 3)
                first[p[9]] = (rot, t, -rot.T @ t, o[o[:, 2] >= 0])
    want = {int(i) for v in first.values() for i in v[3][:, 2]}
    points = {}
    with open(txt / "points3D.txt") as fh:
        for line in fh:
            if line.startswith("#"):
                continue
            p = line.split(" ", 4)
            if len(p) >= 4 and int(p[0]) in want:
                points[int(p[0])] = np.array(list(map(float, p[1:4])))
    cam = [l.split() for l in (txt / "cameras.txt").read_text().splitlines() if l and not l.startswith("#")][0]
    conv, _ = rgo.pick_convention(first, points, int(cam[2]), int(cam[3]))
    return names, np.array(rots), np.array(ts), conv


def cached_poses(txt: Path, cache: Path | None):
    f = txt / "images.txt"
    st = os.stat(f)
    if cache is not None:
        key = hashlib.sha1(f"{os.path.realpath(f)}:{st.st_size}:{int(st.st_mtime)}".encode()).hexdigest()[:16]
        c = cache / f"poses-{key}.npz"
        if c.exists():
            z = np.load(c)
            return [str(n) for n in z["names"]], z["rots"], z["ts"], str(z["conv"])
    names, rots, ts, conv = read_poses(txt)
    if cache is not None:
        cache.mkdir(parents=True, exist_ok=True)
        tmp = cache / f"tmp-{os.getpid()}.npz"
        np.savez(tmp, names=np.array(names), rots=rots, ts=ts, conv=conv)
        tmp.replace(c)
    return names, rots, ts, conv


def read_gps(photos_csv: Path):
    """Frame stem (lower case) -> (lon, lat), and -> capture time (s; 0 when the file has none)."""
    out, times = {}, {}
    for line in photos_csv.read_text().splitlines()[1:]:
        p = line.split(",")
        stem = Path(p[0]).stem.lower()
        out[stem] = (float(p[2]), float(p[1]))
        times[stem] = float(p[4]) if len(p) > 4 and p[4] else 0.0
    return out, times


def misplaced(xy, gps, times, frames, step_m=3.0, gap_s=12.0, min_run=3, far_m=12.0):
    """Frames COLMAP put at a wrong place (several photos on one spot, a photo a whole step ahead).

    Photos of one camera are cut into runs wherever the step between two of them differs from the GPS step by more than
    `step_m`: GPS drifts slowly, so single steps are good. Runs of fewer than `min_run` photos next to such a cut are
    misplaced, and so are runs further than `far_m` from GPS as a whole."""
    off = xy - gps
    mid = np.median(off, 0)
    cam = np.array([f.rsplit("_", 1)[0] if "_" in f else "" for f in frames])
    bad = np.zeros(len(xy), bool)
    order = np.lexsort((times, cam))
    runs, cuts = [[order[0]]], [False]
    for a, b in zip(order[:-1], order[1:]):
        near = cam[a] == cam[b] and times[b] - times[a] <= gap_s
        cut = near and np.linalg.norm(off[b] - off[a]) > step_m
        if near and not cut:
            runs[-1].append(b)
        else:
            runs.append([b]); cuts.append(cut)
    cuts.append(False)
    for k, r in enumerate(runs):
        if (len(r) < min_run and (cuts[k] or cuts[k + 1])) or np.linalg.norm(np.median(off[r], 0) - mid) > far_m:
            bad[r] = True
    return bad


def load_section(scene: Path, section: str, models_dir: str, crs: str | None, cache: Path | None):
    """All usable models of one section. Returns (models, crs, conventions by model name)."""
    ll, times = read_gps(scene / "ingest" / "photos.csv")
    med = np.median(np.array(list(ll.values())), 0)
    crs = resolve_crs(float(med[0]), float(med[1]), crs)
    to_m = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    gps = {k: to_m.transform(*v) for k, v in ll.items()}
    sf = scene / "aligned" / "shifts.json"
    sj = json.loads(sf.read_text()) if sf.exists() else {"models": [], "links": []}
    info = {m["name"]: m for m in sj["models"]}
    gate = scene / "models" / "gps_residual.json"
    collapsed = set(json.loads(gate.read_text()).get("collapsed", [])) if gate.exists() else set()
    base = scene / "scene" / "colmap" / "run" / models_dir
    df = scene / "dead_lens.json"
    dead = json.loads(df.read_text()) if df.exists() else {}
    out, conv_of = [], {}
    if not base.is_dir():
        return out, crs, conv_of
    for mdir in sorted((p for p in base.iterdir() if p.name.isdigit()), key=lambda p: int(p.name)):
        txt = mdir / "txt"
        if mdir.name in collapsed or not (txt / "images.txt").exists():
            continue
        names, rots, ts, conv = cached_poses(txt, cache)
        if len(names) < MIN_IMAGES:
            continue
        cen = -np.einsum("nji,nj->ni", rots, ts)
        images = {n: (rots[i], ts[i], cen[i], None) for i, n in enumerate(names)}
        level, _ = rgo.level_rotation(images, rgo.has_known_up(mdir))
        use = [i for i, n in enumerate(names) if Path(n).stem.lower() in gps]
        cl = cen[use] @ level.T
        utm = np.array([gps[Path(names[i]).stem.lower()] for i in use])
        s, r2, t2 = rgo.fit_similarity_2d(cl[:, :2], utm)
        xy = s * cl[:, :2] @ r2.T + t2
        resid = float(np.median(np.linalg.norm(xy - utm, axis=1)))
        if resid > 10.0:  # collapsed model without a gps_residual.json (D-141)
            continue
        r3 = np.eye(3); r3[:2, :2] = r2
        m = info.get(f"m{mdir.name}", {})
        move = ModelMove.from_entry(m)
        stems = [Path(names[i]).stem for i in use]
        tm = np.array([times[f.lower()] for f in stems])
        ok = ~misplaced(xy, utm, tm, stems)
        if ok.sum() < MIN_IMAGES // 2:
            continue
        shift = move.shift if move.rigid else (move(xy[ok]) - xy[ok]).mean(0)
        r3[:2, :2] = move.rot @ r2
        turn = [r3] * len(use)
        if move.field is not None:  # the field turns directions by up to half a degree
            turn = np.repeat(r3[None], len(use), 0)
            turn[:, :2, :2] = move.turn(xy) @ r2
        # a model that the field puts on the reference counts as anchored like one with marking patches
        anchored = max(int(m.get("anchored_by", 0)), 3 if m.get("field_good", 0) >= 0.5 else 0)
        out.append(Model(section, f"m{mdir.name}", [f for f, k in zip(stems, ok) if k],
                         np.column_stack([move(xy), move.scale * s * cl[:, 2]])[ok],
                         np.array([t @ level @ rots[i].T for t, i in zip(turn, use)])[ok], shift, anchored, resid,
                         [f for f, k in zip(stems, ok) if not k], utm[ok], tm[ok], move0=move,
                         field_good=float(m.get("field_good", 0)) if move.field is not None else None, trusted=FieldTrust(m["field"]) if (m.get("field") or {}).get("good") else None))
        ahead = erp_dirs(conv, np.array([[0.5, 0.5]]), 1, 1)[0]
        m_ = out[-1]
        m_.dead = {f: m_.rots[k] @ (ahead if dead[f] == "front" else -ahead) for k, f in enumerate(m_.frames) if f in dead}
        conv_of[f"m{mdir.name}"] = conv
    # overlap links of align_models.py: raw_b - raw_a = d for one point, kept as ties between the models before any placement
    by = {m.name: m for m in out}
    for l in sj.get("links", []):
        if l["a"] in by and l["b"] in by:
            by[l["a"]].links.append((l["b"], np.array([l["dx"], l["dy"]], float), float(l["score"])))
    return out, crs, conv_of
