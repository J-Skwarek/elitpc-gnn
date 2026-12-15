"""Gallery of events per quality category: python quality_gallery.py <kind> <name> <expr> [n]  (expr over feature dict Q)"""
import sys, glob, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, "/home/jovyan/TPCReco/claude_results/ml_gnn/scripts")
import sp_tools as sp
B = "/home/jovyan/TPCReco/claude_results/ml_gnn"; CR = "/home/jovyan/TPCReco/claude_results"
kind, name, expr = sys.argv[1:4]; n = int(sys.argv[4]) if len(sys.argv) > 4 else 6
Q = dict(np.load(f"{B}/quality/all_{kind}.npz"))
sel = np.where(eval(expr, {"np": np}, {"Q": Q}))[0]
print(name, "selected", len(sel), "of", len(Q["i"]))
pick = np.random.default_rng(0).choice(sel, min(n, len(sel)), replace=False) if len(sel) else []
fig, ax = plt.subplots(len(pick), 3, figsize=(13, 2.6 * max(len(pick), 1)), squeeze=False, constrained_layout=True)
for r, j in enumerate(pick):
    k, i = int(Q["fidx"][j]), int(Q["i"][j])
    img = np.load(f"{B}/lab/tc_{k}_img.npy" if kind == "mc" else f"{CR}/mcdata/data/img_{k}.npy", mmap_mode="r")[i]
    for d in range(3):
        a = ax[r, d]; im = np.asarray(img[d], float)
        a.imshow(im, aspect="auto", origin="lower", cmap="Greys", vmin=0, vmax=max(np.percentile(im, 99.9), 100))
        a.set_title(f"{kind} f{k} ev{i} {'UVW'[d]}: nhit {Q['nhit'][j][d]} nclu {Q['nclu'][j][d]} cm {Q['cm_max'][j][d]:.0f} | nsp {Q['nsp'][j]} cells {Q['cell_lo'][j]}-{Q['cell_hi'][j]} edge {Q['strip_edge'][j]}", fontsize=7)
        a.set_xlabel("time cell", fontsize=7); a.set_ylabel("strip", fontsize=7); a.tick_params(labelsize=6)
fig.savefig(f"{B}/quality/gal_{kind}_{name}.png", dpi=80); print("saved")
