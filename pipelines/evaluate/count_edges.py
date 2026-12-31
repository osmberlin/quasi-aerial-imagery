#!/usr/bin/env python3
"""Exploration: rebuild the street edges of the Lörrach parking count from OSM node ids.

Edge ids of the count app are "<start node>-<end node>"; the path between them is the shortest path over highway ways.
Inputs: an OPL file of the highways (osmium cat of a highway extract) and entries.json, a read-only download of the
count database (project `loerrach`); writes edges_counts_25832.geojson with left/right totals (car, van, lorry/bus)
per count period.

    count_edges.py OPL_DIR OUT_DIR   (expects OPL_DIR/loerrach-hw.opl and OUT_DIR/entries.json)
"""
import json,heapq,collections,sys
from pyproj import Transformer
S,O=sys.argv[1],sys.argv[2]
nodes={}; adj=collections.defaultdict(list); ways=[]
for line in open(f"{S}/loerrach-hw.opl"):
    p=line.split()
    if p[0][0]=="n":
        d={t[0]:t[1:] for t in p[1:]}; nodes[int(p[0][1:])]=(float(d["x"]),float(d["y"]))
    elif p[0][0]=="w":
        nd=[t for t in p if t.startswith("N")][0][1:]; ways.append([int(x[1:]) for x in nd.split(",") if x])
tr=Transformer.from_crs("EPSG:4326","EPSG:25832",always_xy=True)
xy={k:tr.transform(*v) for k,v in nodes.items()}
for w in ways:
    for a,b in zip(w,w[1:]):
        if a in xy and b in xy:
            d=((xy[a][0]-xy[b][0])**2+(xy[a][1]-xy[b][1])**2)**.5; adj[a].append((b,d)); adj[b].append((a,d))
def path(a,b,lim=3000):
    dist={a:0};prev={};h=[(0,a)]
    while h:
        d,u=heapq.heappop(h)
        if u==b: break
        if d>dist.get(u,1e18) or d>lim: continue
        for v,w in adj[u]:
            if d+w<dist.get(v,1e18): dist[v]=d+w;prev[v]=u;heapq.heappush(h,(d+w,v))
    if b not in dist: return None
    r=[b]
    while r[-1]!=a: r.append(prev[r[-1]])
    return r[::-1]
def tot(side):
    ks=("pkw","kleintransporter","lkw_bus")
    return None if all(side.get(k) is None for k in ks) else sum(side.get(k) or 0 for k in ks)
e=json.load(open(f"{O}/entries.json")); feats=[]; miss=[]
for x in e:
    if x["id"].startswith("_meta"): continue
    eid=x["id"].split("/",1)[-1]
    try: a,b=map(int,eid.split("-"))
    except ValueError: miss.append(eid); continue
    pth=path(a,b) if a in xy and b in xy else None
    if not pth: miss.append(eid); continue
    per={}
    for k,v in x["data"]["periods"].items():
        l,r=tot(v.get("left",{})),tot(v.get("right",{}))
        if l is not None or r is not None: per[k]={"left":l,"right":r}
    feats.append({"type":"Feature","properties":{"edge":eid,"periods":per,"counted_at":x["data"].get("counted_at")},
      "geometry":{"type":"LineString","coordinates":[list(xy[n]) for n in pth]}})
json.dump({"type":"FeatureCollection","features":feats},open(f"{O}/edges_counts_25832.geojson","w"))
print(len(feats),"edges, not rebuilt",len(miss))
