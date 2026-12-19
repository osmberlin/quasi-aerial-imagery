"""Crops where GTSIGN (>=0.5) and the Panoramax classifier (not bad) both accept but disagree -> review/disagree.jpg + .csv."""
import csv, glob, json, sys
from pathlib import Path
import cv2, numpy as np


def same_sign(pc, gcodes):
    """Panoramax code (e.g. 350, 274-30) and GTSIGN codes ('350-10;350-20') name the same sign, ignoring variants."""
    if not pc:
        return False
    return any(g == pc or g.startswith(pc + "-") or pc.startswith(g + "-") for g in gcodes.split(";"))
D = Path(sys.argv[1]); rows, tiles = [], []
for f in sorted(glob.glob(str(D / "det/*.json"))):
    j = json.loads(Path(f).read_text())
    for d in j["det"]:
        gid, gc, gconf = d["gtsign"][0]
        pc = d["pnx_code"].replace("DE:", "").split(",")[0]
        if gconf >= 0.5 and pc and not d["pnx"].startswith("bad") and not same_sign(pc, gc):
            k = len(rows); crop = f"crops/{Path(j['frame']).stem}/{d['i']:02d}.jpg"
            im = cv2.imread(str(D / crop)); im = cv2.resize(im, (150, max(1, int(150 * im.shape[0] / im.shape[1]))))[:200]
            im = cv2.copyMakeBorder(im, 0, 200 - im.shape[0], 0, 0, cv2.BORDER_CONSTANT)
            im = cv2.copyMakeBorder(im, 0, 34, 2, 2, cv2.BORDER_CONSTANT, value=(255, 255, 255))
            cv2.putText(im, f"#{k} G {gc.split(';')[0]} {gconf:.2f}", (3, 215), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1)
            cv2.putText(im, f"P {pc} {d['pnx_conf']:.2f}", (3, 230), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 160), 1)
            tiles.append(im); rows.append([k, crop, gc, gconf, d["pnx_code"], d["pnx_conf"]])
while len(tiles) % 8: tiles.append(np.full_like(tiles[0], 255))
cv2.imwrite(str(D / "review/disagree.jpg"), np.vstack([np.hstack(tiles[i:i + 8]) for i in range(0, len(tiles), 8)]), [cv2.IMWRITE_JPEG_QUALITY, 85])
csv.writer(open(D / "review/disagree.csv", "w", newline="")).writerows([["tile", "crop", "gtsign", "gtsign_conf", "pnx", "pnx_conf"]] + rows)
print(len(rows), "disagreements")
