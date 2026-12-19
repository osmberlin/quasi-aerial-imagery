"""Contact sheet of the best crop per located sign (random sample) + agreement table GTSIGN vs Panoramax.

python -I contact_sheet.py RUN_DIR GEOJSON N_SAMPLE SEED
Writes RUN_DIR/review/sheet_<seed>.jpg (numbered tiles) and RUN_DIR/review/sample_<seed>.csv
(id, labels) for a hand check, and prints per-detection agreement counts over all of RUN_DIR/det.
"""
import csv, glob, json, random, sys
from collections import Counter
from pathlib import Path
import cv2, numpy as np


def same_sign(pc, gcodes):
    """Panoramax code (e.g. 350, 274-30) and GTSIGN codes ('350-10;350-20') name the same sign, ignoring variants."""
    if not pc:
        return False
    return any(g == pc or g.startswith(pc + "-") or pc.startswith(g + "-") for g in gcodes.split(";"))

D, GJ, N, SEED = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
feats = json.loads(GJ.read_text())["features"]
random.seed(SEED)
sample = random.sample(feats, min(N, len(feats)))
(D / "review").mkdir(exist_ok=True)
tiles, rows = [], []
for k, f in enumerate(sample):
    p = f["properties"]
    im = cv2.imread(str(D / p["best_crop"]))
    im = cv2.resize(im, (150, max(1, int(150 * im.shape[0] / im.shape[1]))))[:200]
    im = cv2.copyMakeBorder(im, 0, 200 - im.shape[0], 0, 0, cv2.BORDER_CONSTANT)
    im = cv2.copyMakeBorder(im, 0, 34, 2, 2, cv2.BORDER_CONSTANT, value=(255, 255, 255))
    cv2.putText(im, f"#{k} {p['traffic_sign']}", (3, 215), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 1)
    cv2.putText(im, f"pnx {p['pnx_code'][:14]} n{p['n_frames']}", (3, 230), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (0, 0, 160), 1)
    tiles.append(im)
    rows.append([k, p["id"], p["traffic_sign"], p["stvo_class_numbers"], p["gtsign_conf_median"], p["pnx_code"], p["position"],
                 p["n_frames"], p["best_crop"]])
cols = 8
while len(tiles) % cols:
    tiles.append(np.full_like(tiles[0], 255))
sheet = np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)])
cv2.imwrite(str(D / "review" / f"sheet_{SEED}.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 88])
with open(D / "review" / f"sample_{SEED}.csv", "w", newline="") as fh:
    csv.writer(fh).writerows([["tile", "sign_id", "traffic_sign", "gtsign_classes", "gtsign_conf", "pnx_code", "position",
                               "n_frames", "crop", "hand_check"]] + [r + [""] for r in rows])

# per-detection agreement over all detections
agree = Counter()
for f in glob.glob(str(D / "det/*.json")):
    for d in json.loads(Path(f).read_text())["det"]:
        gid, gcodes, gc = d["gtsign"][0]
        pc = d["pnx_code"].replace("DE:", "").split(",")[0]
        g_ok, p_ok = gc >= 0.5, bool(pc) and not d["pnx"].startswith("bad")
        if not g_ok and not p_ok:
            agree["both reject"] += 1
        elif g_ok and p_ok:
            agree["both accept, same" if same_sign(pc, gcodes) else "both accept, different"] += 1
        elif g_ok:
            agree["only GTSIGN accepts"] += 1
        else:
            agree["only Panoramax accepts"] += 1
print(dict(agree))
