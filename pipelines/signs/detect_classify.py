"""Sign detection + two classifiers on ERP frames (resumable, one JSON per frame).

python -I detect_classify.py WEIGHTS_DIR FRAMES_DIR OUT_DIR NAMES_FILE
  WEIGHTS_DIR: the detector (env SIGN_DETECTOR, default yolo11m_panoramax.pt), classify_de_road_signs.pt,
               de_road_signs_mapping.csv, gtsign_vit/ (config.json, model.safetensors), gtsign_classes.csv (README.md)
  NAMES_FILE : frame file names to process, one per line, in order
Per frame: 8 pinhole views (yaw step 45 deg, pitch 0, hfov 72 deg, VIEW px), detector `sign` boxes >= 0.30,
crop with 10 % margin, Panoramax classifier (top-1, DE code via CSV, quoted-safe) and GTSIGN-220 ViT
(top-3). Writes OUT/det/<frame>.json and OUT/crops/<frame>/<i>.jpg. The box centre is also given in ERP
pixels (u, v) of the frame, for triangulation.
"""
import csv, json, os, sys, time
from pathlib import Path
import cv2, numpy as np, torch
from PIL import Image
from ultralytics import YOLO
from transformers import ViTForImageClassification

W, FRAMES, OUT, NAMES = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4])
VIEW, HFOV, CONF, YAWS = 1280, 72.0, 0.30, list(range(0, 360, 45))
BATCH = int(os.environ.get("SIGN_BATCH", "2"))
dev = "mps" if torch.backends.mps.is_available() else "cpu"
det = YOLO(str(W / os.environ.get("SIGN_DETECTOR", "yolo11m_panoramax.pt")))
pcls = YOLO(str(W / "classify_de_road_signs.pt"))
pmap = {r[0]: ",".join(r[1:]) for r in list(csv.reader(open(W / "de_road_signs_mapping.csv")))[1:]}
vit = ViTForImageClassification.from_pretrained(str(W / "gtsign_vit")).eval().to(dev)
gdesc = {r["Class_ID"].strip(): r["StVO_Sign_Number"].strip() for r in csv.DictReader(open(W / "gtsign_classes.csv"))}
SIGN = [k for k, v in det.names.items() if v == "sign"][0]
F = (VIEW / 2) / np.tan(np.radians(HFOV / 2))
(OUT / "det").mkdir(parents=True, exist_ok=True)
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


def gtsign(crop_bgr):
    im = cv2.resize(cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB), (224, 224), interpolation=cv2.INTER_LINEAR)
    x = torch.from_numpy((im.astype(np.float32) / 255.0 - 0.5) / 0.5).permute(2, 0, 1)[None].to(dev)
    with torch.no_grad():
        p = vit(pixel_values=x).logits.softmax(-1)[0].cpu()
    top = p.topk(3)
    ids = [vit.config.id2label[int(i)].replace("LABEL_", "") for i in top.indices]
    return [(i, gdesc.get(i, "?"), round(float(c), 3)) for i, c in zip(ids, top.values)]


names = [n.strip() for n in NAMES.read_text().splitlines() if n.strip()]
t_start, done = time.time(), 0
for n in names:
    outj = OUT / "det" / (Path(n).stem + ".json")
    if outj.exists():
        continue
    t0 = time.time()
    erp = cv2.imread(str(FRAMES / n))
    if erp is None:
        print("unreadable", n, flush=True)
        continue
    h, w = erp.shape[:2]
    views = {yaw: cv2.remap(erp, *view_maps(w, h, yaw), cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP) for yaw in YAWS}
    # views in small batches: all 8 at 1280 px at once raise the memory peak (R-254)
    res = [r for k in range(0, len(YAWS), BATCH)
           for r in det.predict([views[y] for y in YAWS[k:k + BATCH]], imgsz=VIEW, conf=CONF, device=dev, verbose=False)]
    rows = []
    cdir = OUT / "crops" / Path(n).stem
    for yaw, r in zip(YAWS, res):
        for b in r.boxes:
            if int(b.cls) != SIGN:
                continue
            x1, y1, x2, y2 = b.xyxy[0].tolist()
            mx, my = 0.1 * (x2 - x1), 0.1 * (y2 - y1)
            crop = views[yaw][max(0, int(y1 - my)):int(y2 + my), max(0, int(x1 - mx)):int(x2 + mx)]
            if crop.size == 0:
                continue
            pr = pcls.predict(Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)), device=dev, verbose=False)[0]
            pname = pcls.names[pr.probs.top1]
            u, v = view_to_erp((x1 + x2) / 2, (y1 + y2) / 2, yaw, w, h)
            ut, vt = view_to_erp((x1 + x2) / 2, y1, yaw, w, h)
            ub, vb = view_to_erp((x1 + x2) / 2, y2, yaw, w, h)
            i = len(rows)
            cdir.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(cdir / f"{i:02d}.jpg"), crop)
            rows.append(dict(i=i, yaw=yaw, box=[round(x1), round(y1), round(x2), round(y2)], det_conf=round(float(b.conf), 3),
                             box_h_px=round(y2 - y1, 1), box_w_px=round(x2 - x1, 1), erp_uv=[round(u, 1), round(v, 1)],
                             erp_v_top_bottom=[round(vt, 1), round(vb, 1)], pnx=pname, pnx_code=pmap.get(pname, ""),
                             pnx_conf=round(float(pr.probs.top1conf), 3), gtsign=gtsign(crop)))
    outj.write_text(json.dumps(dict(frame=n, w=w, h=h, view=VIEW, hfov=HFOV, s=round(time.time() - t0, 2), det=rows)))
    done += 1
    if done % 20 == 0:
        el = time.time() - t_start
        print(f"{done} frames, {el / done:.2f} s/frame, last {n} {len(rows)} dets", flush=True)
print("finished", done, "frames in", round(time.time() - t_start), "s", flush=True)
