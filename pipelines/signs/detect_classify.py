"""Sign detection + two classifiers on ERP frames (resumable, one JSON per frame).

python -I detect_classify.py WEIGHTS_DIR FRAMES_DIR OUT_DIR NAMES_FILE
  WEIGHTS_DIR: the detector (env SIGN_DETECTOR, default yolo11m_panoramax.pt), classify_de_road_signs.pt,
               de_road_signs_mapping.csv, gtsign_vit/ (config.json, model.safetensors), gtsign_classes.csv (README.md)
  NAMES_FILE : frame file names to process, one per line, in order
Per frame: 8 pinhole views (yaw step 45 deg, pitch 0, hfov 72 deg, VIEW px), detector `sign` boxes >= 0.10,
crop with 10 % margin, Panoramax classifier (DE code via CSV, quoted-safe) and GTSIGN-220 ViT. Writes
OUT/det/<frame>.json and OUT/crops/<frame>/<i>.jpg. The box centre is also given in ERP pixels (u, v) of the
frame, for triangulation. Boxes >= 0.30 are in `det`, weaker ones in `det_low` (same fields, no crop file);
fields: README.md, "Detection files".
Environment: SIGN_BATCH (views per detector call, default 4), SIGN_PRECISION (16 or 32, default 16 on the GPU),
SIGN_BAND (rows "top,bottom" of the view given to the detector, default all; see README.md).
The next frame is decoded and cut into views in a background thread while the GPU works on the current one.
"""
import csv, json, os, resource, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

VIEW, HFOV, YAWS = 1280, 72.0, list(range(0, 360, 45))
CONF, CONF_LOW = 0.30, 0.10   # boxes >= CONF go to `det`, those between the two to `det_low`
CLS_BATCH = 32                # crops per classifier call
METAL_CACHE = 1.6e9           # bytes of Metal memory above which PyTorch's cache is emptied after a frame
F = (VIEW / 2) / np.tan(np.radians(HFOV / 2))
_maps = {}


def view_maps(w, h, yaw):
    key = (w, h, yaw)
    if key not in _maps:
        u, v = np.meshgrid(np.arange(VIEW) - VIEW / 2 + 0.5, np.arange(VIEW) - VIEW / 2 + 0.5)
        lon = np.arctan2(u, F) + np.radians(yaw)
        lat = np.arctan2(-v, np.hypot(u, F))
        _maps[key] = ((((lon / (2 * np.pi) + 0.5) % 1.0) * w).astype(np.float32), ((0.5 - lat / np.pi) * h).astype(np.float32))
    return _maps[key]


def view_to_erp(x, y, yaw, w, h):
    lon = np.arctan2(x - VIEW / 2, F) + np.radians(yaw)
    lat = np.arctan2(-(y - VIEW / 2), np.hypot(x - VIEW / 2, F))
    return float(((lon / (2 * np.pi) + 0.5) % 1.0) * w), float((0.5 - lat / np.pi) * h)


def load_views(path):
    """Decode one frame and cut its views; (w, h, views) or None when it cannot be read."""
    erp = cv2.imread(str(path))
    if erp is None:
        return None
    h, w = erp.shape[:2]
    return w, h, [cv2.remap(erp, *view_maps(w, h, yaw), cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP) for yaw in YAWS]


def prefetch(names, load):
    """Yield (name, load(name)); the next item is loaded in one background thread, never more than one ahead."""
    with ThreadPoolExecutor(1) as pool:
        ahead = pool.submit(load, names[0]) if names else None
        for k, n in enumerate(names):
            cur = ahead.result()
            ahead = pool.submit(load, names[k + 1]) if k + 1 < len(names) else None
            yield n, cur


def crop_of(view, box):
    """The box with a 10 % margin, cut from its view."""
    x1, y1, x2, y2 = box
    mx, my = 0.1 * (x2 - x1), 0.1 * (y2 - y1)
    return view[max(0, int(y1 - my)):int(y2 + my), max(0, int(x1 - mx)):int(x2 + mx)]


def decode_boxes_in_fp32(head):
    """Let a half-precision YOLO head compute its box coordinates in fp32.

    fp16 has steps of 0.5 px above 512 and of 1 px above 1024, too coarse for signs of 20 px. The network itself stays
    in fp16; only the last step (distances and anchors to pixels) is computed in fp32.
    """
    decode = head._inference
    head.dfl.float()
    head.shape = None  # build the anchors again, in fp32

    def in_fp32(x):
        shapes_only = [f.new_zeros(1).float().expand(f.shape) for f in x["feats"]]
        return decode(dict(x, boxes=x["boxes"].float(), scores=x["scores"].float(), feats=shapes_only))
    head._inference = in_fp32


def order_boxes(boxes):
    """Boxes (yaw index, xyxy, conf) >= CONF first, in detector order, then the weaker ones: the number `i` of a
    strong box, and with it its crop file, does not depend on the weak ones."""
    return [b for b in boxes if b[2] >= CONF], [b for b in boxes if b[2] < CONF]


def main(weights, frames, out, names_file):
    import torch
    from PIL import Image
    from transformers import ViTForImageClassification
    from ultralytics import YOLO

    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    batch = int(os.environ.get("SIGN_BATCH", "4"))
    prec = int(os.environ.get("SIGN_PRECISION", "16")) if dev != "cpu" else 32
    top, bottom = (int(x) for x in os.environ.get("SIGN_BAND", f"0,{VIEW}").split(","))
    det = YOLO(str(weights / os.environ.get("SIGN_DETECTOR", "yolo11m_panoramax.pt")))
    pcls = YOLO(str(weights / "classify_de_road_signs.pt"))
    pmap = {r[0]: ",".join(r[1:]) for r in list(csv.reader(open(weights / "de_road_signs_mapping.csv")))[1:]}
    vit = ViTForImageClassification.from_pretrained(str(weights / "gtsign_vit"), dtype=torch.float16 if prec == 16 else torch.float32)
    vit = vit.eval().to(dev)
    gdesc = {r["Class_ID"].strip(): r["StVO_Sign_Number"].strip() for r in csv.DictReader(open(weights / "gtsign_classes.csv"))}
    sign = [k for k, v in det.names.items() if v == "sign"][0]
    quantize = 16 if prec == 16 else None
    if prec == 16:  # the first call loads the model in fp16; the head can be changed after it
        det.predict(np.zeros((bottom - top, VIEW, 3), np.uint8), imgsz=VIEW, device=dev, quantize=quantize, verbose=False)
        decode_boxes_in_fp32(det.predictor.model.model.model[-1])

    def panoramax(crops):
        """Top 5 [class, DE code, probability] per crop."""
        res = []
        for k in range(0, len(crops), CLS_BATCH):
            ims = [Image.fromarray(cv2.cvtColor(c, cv2.COLOR_BGR2RGB)) for c in crops[k:k + CLS_BATCH]]
            for r in pcls.predict(ims, device=dev, quantize=quantize, verbose=False):
                p = r.probs.data.float().cpu().topk(5)
                res.append([[pcls.names[int(i)], pmap.get(pcls.names[int(i)], ""), float(c)] for i, c in zip(p.indices, p.values)])
        return res

    def gtsign(crops):
        """Top 5 [class id, StVO numbers, probability] per crop."""
        res = []
        for k in range(0, len(crops), CLS_BATCH):
            ims = np.stack([cv2.resize(cv2.cvtColor(c, cv2.COLOR_BGR2RGB), (224, 224), interpolation=cv2.INTER_LINEAR)
                            for c in crops[k:k + CLS_BATCH]])
            x = torch.from_numpy((ims.astype(np.float32) / 255.0 - 0.5) / 0.5).permute(0, 3, 1, 2).to(dev, vit.dtype)
            with torch.inference_mode():
                p = vit(pixel_values=x).logits.float().softmax(-1).cpu().topk(5)
            for idx, val in zip(p.indices, p.values):
                ids = [vit.config.id2label[int(i)].replace("LABEL_", "") for i in idx]
                res.append([[i, gdesc.get(i, "?"), float(c)] for i, c in zip(ids, val)])
        return res

    (out / "det").mkdir(parents=True, exist_ok=True)
    names = [n.strip() for n in names_file.read_text().splitlines() if n.strip()]
    names = [n for n in names if not (out / "det" / (Path(n).stem + ".json")).exists()]
    metal = 0
    t_start, t0, done, n_low, n_all, clock = time.time(), time.time(), 0, 0, 0, dict(wait=0.0, detect=0.0, classify=0.0)
    for n, loaded in prefetch(names, lambda n: load_views(frames / n)):
        t1 = time.time()
        if loaded is None:
            print("unreadable", n, flush=True)
            t0 = time.time()
            continue
        w, h, views = loaded
        boxes = []
        # views in small batches: all 8 at 1280 px at once raise the memory peak (R-254)
        for k in range(0, len(YAWS), batch):
            part = [np.ascontiguousarray(v[top:bottom]) for v in views[k:k + batch]]
            for j, r in enumerate(det.predict(part, imgsz=VIEW, conf=CONF_LOW, device=dev, quantize=quantize, verbose=False)):
                for *xyxy, conf, cls in r.boxes.data.float().cpu().tolist():
                    if int(cls) == sign:
                        box = (xyxy[0], xyxy[1] + top, xyxy[2], xyxy[3] + top)
                        if crop_of(views[k + j], box).size:
                            boxes.append((k + j, box, conf))
        t2 = time.time()
        strong, low = order_boxes(boxes)
        crops = [crop_of(views[v], box) for v, box, _ in strong + low]
        ptop, gtop = panoramax(crops), gtsign(crops)
        cdir = out / "crops" / Path(n).stem
        if strong:
            cdir.mkdir(parents=True, exist_ok=True)
        rows = []
        for i, (v, (x1, y1, x2, y2), conf) in enumerate(strong + low):
            yaw = YAWS[v]
            eu, ev = view_to_erp((x1 + x2) / 2, (y1 + y2) / 2, yaw, w, h)
            _, vt = view_to_erp((x1 + x2) / 2, y1, yaw, w, h)
            _, vb = view_to_erp((x1 + x2) / 2, y2, yaw, w, h)
            if i < len(strong):
                cv2.imwrite(str(cdir / f"{i:02d}.jpg"), crops[i])
            p, g = ptop[i], gtop[i]
            rows.append(dict(i=i, yaw=yaw, box=[round(x1), round(y1), round(x2), round(y2)], det_conf=round(conf, 3) if i < len(strong) else min(round(conf, 3), CONF - 0.001),
                             box_h_px=round(y2 - y1, 1), box_w_px=round(x2 - x1, 1), erp_uv=[round(eu, 1), round(ev, 1)],
                             erp_v_top_bottom=[round(vt, 1), round(vb, 1)], pnx=p[0][0], pnx_code=p[0][1],
                             pnx_conf=round(p[0][2], 3), gtsign=[[a, b, round(c, 3)] for a, b, c in g[:3]],
                             pnx_top5=[[a, b, round(c, 4)] for a, b, c in p], gtsign_top5=[[a, b, round(c, 4)] for a, b, c in g]))
        t3 = time.time()
        # written beside the final name first: a kill in the middle must not leave half a file that counts as done
        tmp = out / "det.tmp"
        tmp.write_text(json.dumps(dict(schema=2, frame=n, w=w, h=h, view=VIEW, hfov=HFOV, s=round(t3 - t0, 2),
                                       det=rows[:len(strong)], det_low=rows[len(strong):])))
        tmp.replace(out / "det" / (Path(n).stem + ".json"))
        for key, dt in (("wait", t1 - t0), ("detect", t2 - t1), ("classify", t3 - t2)):
            clock[key] += dt
        t0 = time.time()
        done, n_all, n_low = done + 1, n_all + len(rows), n_low + len(low)
        if dev == "mps":
            metal = max(metal, torch.mps.driver_allocated_memory())
            if torch.mps.driver_allocated_memory() > METAL_CACHE:  # crops come in every batch size; the cache keeps buffers for each
                torch.mps.empty_cache()
        if done % 20 == 0:
            print(f"{done} frames, {(t0 - t_start) / done:.2f} s/frame, last {n} {len(strong)} dets", flush=True)
    el = time.time() - t_start
    print("finished", done, "frames in", round(el), "s", flush=True)
    if done:
        gpu = f", peak Metal {metal / 1e6:.0f} MB" if dev == "mps" else ""
        print(f"{el / done:.3f} s/frame ({', '.join(f'{k} {v / done:.3f}' for k, v in clock.items())}); {n_all / done:.1f} crops per "
              f"frame, {n_low / done:.1f} of them below {CONF}; peak RSS {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:.0f} MB{gpu}", flush=True)


if __name__ == "__main__":
    main(*(Path(a) for a in sys.argv[1:5]))
