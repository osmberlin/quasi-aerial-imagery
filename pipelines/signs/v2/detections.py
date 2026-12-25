"""Detections of detect_classify.py as arrays: one entry per seen sign and frame, with a soft class.

Reads both formats: schema 1 (`det` with boxes >= 0.30, Panoramax top 1, GTSIGN top 3) and schema 2 (also `det_low`
with boxes from 0.10, top 5 of both classifiers). A `weak` entry (box < 0.30, or a crop without a usable class) may
confirm a sign but never create one.
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np

DET_CONF_MIN = 0.30
NO_CODE = ("", "-", "?")   # GTSIGN classes that are no traffic signs of the StVO: tow-away zone and fire brigade access boards
F_VIEW = lambda view, hfov: view / 2 / math.tan(math.radians(hfov / 2))  # noqa: E731


def load_pnx_codes(weights: Path) -> set:
    with open(weights / "de_road_signs_mapping.csv") as fh:
        return {c.strip() for row in list(csv.reader(fh))[1:] for c in row[1:2] if c.strip().startswith("DE:")}


def gtsign_is_new(gcode: str, pnx_codes: set) -> bool:
    """The Panoramax model has no class for this GTSIGN code."""
    return not any(("DE:" + g) in pnx_codes or ("DE:" + g.split("-")[0]) in pnx_codes for g in gcode.split(";"))


def class_of(d: dict, pnx_codes: set):
    """(code without DE:, classifier 'p' or 'g', confidence) by the precedence of D-136, or None for a reject.
    Same rule as key_of() of locate_signs.py, but the GTSIGN classes in NO_CODE never win."""
    _, gcode, gconf = d["gtsign"][0]
    if gcode in NO_CODE:
        gconf = 0.0
    bad = d["pnx"].startswith("bad")
    p_ok = bool(d["pnx_code"]) and d["pnx_conf"] >= 0.5 and not bad
    g_new = gconf >= 0.8 and gtsign_is_new(gcode, pnx_codes)
    if p_ok and not g_new:
        return first_code(d["pnx_code"]), "p", d["pnx_conf"]
    if bad and not g_new:
        return None
    if gconf >= 0.5:
        return first_code(gcode), "g", gconf
    return None


def first_code(code: str) -> str:
    return code.replace("DE:", "").replace(";", ",").split(",")[0].strip()


def base(code: str) -> str:
    """Code without its variant: 283-10 and 283 are one class. Speeds and turn directions stay apart."""
    head, _, tail = code.partition("-")
    return code if tail and (head.startswith("274") or head in ("209", "220", "1000", "103", "121")) else head


def class_votes(d: dict, pnx_codes: set) -> dict:
    """Class (base code) -> probability, summing to at most 1; the winner of D-136 gets its confidence, the other
    names of both classifiers share what is left. The rest is 'unknown'."""
    win = class_of(d, pnx_codes)
    alt = {}
    pnx = d.get("pnx_top5") or [[d["pnx"], d["pnx_code"], d["pnx_conf"]]]
    gts = d.get("gtsign_top5") or d["gtsign"]
    for lst, w in ((pnx, 0.6), (gts, 0.4)):
        for name, code, conf in lst:
            if code and code not in NO_CODE and not str(name).startswith("bad"):
                b = base(first_code(code))
                alt[b] = alt.get(b, 0.0) + w * conf
    if win is None:
        return {k: 0.5 * v for k, v in alt.items()}
    b = base(win[0])
    out = {b: win[2]}
    rest = {k: v for k, v in alt.items() if k != b}
    scale = min(1.0, (1 - win[2]) / max(sum(rest.values()), 1e-9))
    out.update({k: v * scale for k, v in rest.items() if v * scale > 0.02})
    return out


def is_sure(d: dict) -> bool:
    """A sign seen from one place only is kept when GTSIGN is sure or both classifiers agree (as locate_signs.py)."""
    _, gcode, gconf = d["gtsign"][0]
    if gcode in NO_CODE:
        return False
    pc = first_code(d["pnx_code"]) if d["pnx_code"] else ""
    same = bool(pc) and any(g == pc or g.startswith(pc + "-") or pc.startswith(g + "-") for g in gcode.split(";"))
    return gconf >= 0.8 or (gconf >= 0.5 and same)


def angular_width(d: dict, view: int, hfov: float) -> float:
    """Angle (rad) between the left and right edge of the box at its middle row."""
    f = F_VIEW(view, hfov)
    y = (d["box"][1] + d["box"][3]) / 2 - view / 2
    a, b = (np.array([x - view / 2, y, f]) for x in (d["box"][0], d["box"][2]))
    return float(np.arccos(np.clip(a @ b / np.linalg.norm(a) / np.linalg.norm(b), -1, 1)))


def frame_entries(j: dict, pnx_codes: set) -> list[dict]:
    """The signs of one frame. Neighbouring views overlap by 27 degrees, so one sign can have two boxes: boxes whose
    centres are closer than 0.4 box heights are one entry (the box not cut by the view edge wins, then the larger)."""
    view, hfov, rows = j.get("view", 1280), j.get("hfov", 72.0), []
    for low, lst in ((False, j["det"]), (True, j.get("det_low", []))):
        for d in lst:
            if d["pnx"] in ("bad:back", "bad:buildings", "bad:windows") and class_of(d, pnx_codes) is None:
                continue
            win = class_of(d, pnx_codes)
            u, v = d["erp_uv"]
            top, bot = d["erp_v_top_bottom"]
            rows.append(dict(i=d["i"], u=u, v=v, ang_h=max(abs(bot - top) / j["h"] * math.pi, 1e-3),
                             ang_w=max(angular_width(d, view, hfov), 1e-3), box_h=float(d["box_h_px"]), conf=d["det_conf"],
                             cut=d["box"][0] <= 2 or d["box"][2] >= view - 2, weak=low or d["det_conf"] < DET_CONF_MIN or win is None,
                             win=win, votes=class_votes(d, pnx_codes), sure=is_sure(d), box=d["box"], yaw=d["yaw"]))
    rows.sort(key=lambda r: (r["weak"], r["cut"], -r["box_h"] * r["conf"]))
    keep = []
    for r in rows:
        la = (0.5 - r["v"] / j["h"]) * math.pi
        for o in keep:
            du = abs(r["u"] - o["u"]); du = min(du, j["w"] - du) / j["w"] * 2 * math.pi * math.cos(la)
            dv = (r["v"] - o["v"]) / j["h"] * math.pi
            if math.hypot(du, dv) < 0.4 * max(r["ang_h"], o["ang_h"]) or (
                    r["cut"] and math.hypot(du, dv) < 0.75 * max(o["ang_w"], o["ang_h"]) and abs(dv) < 0.3 * o["ang_h"]):
                break
        else:
            keep.append(r)
    return keep


def load_run(det_dir: Path, pnx_codes: set) -> dict:
    """Frame stem -> dict(w, h, rows). Frames without a file were not run through the detector."""
    out = {}
    for f in sorted(det_dir.glob("*.json")):
        j = json.loads(f.read_text())
        out[Path(j["frame"]).stem] = dict(file=j["frame"], w=j["w"], h=j["h"], rows=frame_entries(j, pnx_codes))
    return out
