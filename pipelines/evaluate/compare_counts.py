#!/usr/bin/env python3
"""Exploration: compare car layers with the Lörrach parking count, per street edge.

For every count edge that the photo track covers (share of 5 m samples within 12 m of a photo), the cars of a layer
whose centre lies within MAXD metres of the edge (not beyond its ends) are compared with the mean count of the
periods (left + right; car, van, lorry/bus). Layers are read from <section>/cars-explore-2026-12-31/<FILE>; cars of
overlapping sections closer than 1.5 m count once. The counts were made on other days than the photos.

    compare_counts.py FILE [MAXD]
"""
import json,glob,sys,csv
import numpy as np
from pyproj import Transformer
from scipy.spatial import cKDTree
R = sys.argv[3] if len(sys.argv) > 3 else "data/2026-09-loerrach-max2"
fname=sys.argv[1] if len(sys.argv)>1 else "cars_photo.geojson"
MAXD=float(sys.argv[2]) if len(sys.argv)>2 else 8.0
t=Transformer.from_crs("EPSG:4326","EPSG:25832",always_xy=True)
C=[]
for f in sorted(glob.glob(f"{R}/sections/S0*/cars-explore-2026-12-31/{fname}")):
    for ft in json.load(open(f))["features"]:
        if ft["properties"].get("kind","car")!="car": continue
        C.append(np.mean([t.transform(*q) for q in ft["geometry"]["coordinates"][0][:4]],0))
C=np.array(C)
# dedupe across section overlaps
keep=np.ones(len(C),bool); tr=cKDTree(C)
for i,j in sorted(tr.query_pairs(1.5)):
    if keep[i] and keep[j]: keep[j]=False
C=C[keep]
cams=[]
for f in glob.glob(f"{R}/sections/S0*/ingest/photos.csv"):
    for row in csv.reader(open(f)):
        try: cams.append(t.transform(float(row[2]),float(row[1])))
        except: pass
cams=np.array([c for c in cams if c]); ct=cKDTree(cams); cart=cKDTree(C)
E_=json.load(open(f"{R}/counts-2026-12-31/edges_counts_25832.geojson"))["features"]
rows=[]
for e in E_:
    L=np.array(e["geometry"]["coordinates"])
    seg=np.diff(L,axis=0); ln=np.linalg.norm(seg,axis=1); total=ln.sum()
    if total<20: continue
    s=np.linspace(0,total,max(int(total/5),2)); cum=np.concatenate([[0],np.cumsum(ln)])
    smp=np.array([L[min(np.searchsorted(cum,x,side="right")-1,len(seg)-1)]+seg[min(np.searchsorted(cum,x,side="right")-1,len(seg)-1)]/max(ln[min(np.searchsorted(cum,x,side="right")-1,len(seg)-1)],1e-9)*(x-cum[min(np.searchsorted(cum,x,side="right")-1,len(seg)-1)]) for x in s])
    cov=(ct.query(smp)[0]<12).mean()
    per=[v for v in e["properties"]["periods"].values() if v["left"] is not None and v["right"] is not None]
    if not per: continue
    ref=np.mean([v["left"]+v["right"] for v in per])
    # cars near this edge: nearest edge point within MAXD, not beyond ends
    cand=cart.query_ball_point(smp, MAXD+3); cand=set(i for c in cand for i in c)
    n=0
    for i in cand:
        p=C[i]; best=1e9
        for a,d,l in zip(L[:-1],seg,ln):
            u=np.clip((p-a)@d/max(l*l,1e-9),0,1); best=min(best,np.linalg.norm(a+u*d-p))
        if best<=MAXD: n+=1
    rows.append((e["properties"]["edge"],round(total),round(cov,2),ref,n))
json.dump(rows,open(f"{R}/counts-2026-12-31/compare_{fname.split('.')[0]}.json","w"))
r=np.array([(x[2],x[3],x[4],x[1]) for x in rows])
for thr in (0.5,0.8,0.95):
    m=r[:,0]>=thr
    if m.sum()<3: continue
    ref,ours=r[m,1],r[m,2]
    print(f"coverage>={thr}: edges {m.sum()}, length {r[m,3].sum()/1000:.1f} km, counted {ref.sum():.0f}, ours {ours.sum():.0f}, ratio {ours.sum()/max(ref.sum(),1):.2f}, corr {np.corrcoef(ref,ours)[0,1]:.2f}, MAE {np.abs(ours-ref).mean():.1f}, median rel err {np.median(np.abs(ours-ref)/np.maximum(ref,1)):.2f}")
print("cars total (deduped)",len(C))
