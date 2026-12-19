"""Quick start on the example events shipped in examples/ (190 mbar Geant4 MC, the conditions of the g190 model).

    python3 scripts/quickstart.py [cpu|cuda:0]

1. the 100 labelled example graphs: predict, compare with the MC truth;
2. the raw images of 20 of those events: build the graphs from the images (hits, deconvolution, spacepoints), predict,
   compare with step 1 on the same events.
"""
import os, sys, time, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
import gnn_model as gm, gnn_datasets as gd

dev = sys.argv[1] if len(sys.argv) > 1 else ("cuda:0" if torch.cuda.is_available() else "cpu")
model, args = gm.load_model("g190", "best", dev)
print(f"model g190: {sum(p.numel() for p in model.parameters()):,} parameters, device {dev}")

# 1. labelled graphs + truth
t0 = time.time()
G, meta = gd.load_graphs("example190")
P = gm.predict(model, G)
T = gd.truth_and_reco(meta, P)
print(f"\n[1] {meta['desc']}\n    {len(G)} events predicted in {time.time() - t0:.1f} s")
sel = (T["rt"] == 1) & T["cont"] & np.isfinite(P["vtx"][:, 0]) & np.isfinite(P["aend"][:, 0])
dv = np.linalg.norm(P["vtx"] - T["t_vtx"], axis=1)[sel]
dL = (np.linalg.norm(P["aend"] - P["vtx"], axis=1) - np.linalg.norm(T["t_aend"] - T["t_vtx"], axis=1))[sel]
rs = lambda x: 0.741 * np.subtract(*np.percentile(x, [75, 25]))
print(f"    contained 16O(g,a)12C events with a result: {sel.sum()}")
print(f"    vertex error median {np.median(dv):.2f} mm; alpha length bias {np.median(dL):+.2f} mm, sigma_rob {rs(dL):.2f} mm")

# 2. raw images -> graphs -> prediction
t0 = time.time()
Gi, mi = gd.load_graphs("example190_images")
Pi = gm.predict(model, Gi)
print(f"\n[2] {mi['desc']}\n    {len(Gi)} events: graphs built and predicted in {time.time() - t0:.1f} s")
ev = list(np.load(mi["images"])["event"])
row = {int(s[1]): j for j, s in enumerate(P["src"])}
j = np.array([row[int(e)] for e in ev])
d = np.linalg.norm(Pi["vtx"] - P["vtx"][j], axis=1)
print(f"    vertex from the images vs from the labelled graphs (same events): median difference {np.nanmedian(d):.3f} mm")
