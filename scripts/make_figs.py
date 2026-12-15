"""Figures for the spacepoint study (ml_gnn/fig/)."""
import sys, os, glob, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sp_tools as sp
import sp_study as ss

B = "/home/jovyan/TPCReco/claude_results/ml_gnn"
os.makedirs(f"{B}/fig", exist_ok=True)
C_MC, C_DATA, C_GHOST, C_REAL = "#2a6fdb", "#e0623a", "#c8c8c8", "#2a6fdb"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e6e6e6", "grid.linewidth": 0.6})


def load(p):
    fs = [np.load(f) for f in sorted(glob.glob(p))]
    return {k: np.concatenate([f[k] for f in fs]) for k in fs[0].files}


M, D = load(f"{B}/sp/mc_*.npz"), load(f"{B}/sp/data_*.npz")

# ---- 1. purity vs |cos theta_z| --------------------------------------------------------------------------------
bins = np.array([0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0001])
xc = 0.5 * (bins[1:] + bins[:-1])
def binned(X, key):
    out = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (X["ev_a_cosz"] >= lo) & (X["ev_a_cosz"] < hi)
        v = X[key][m]; v = v[np.isfinite(v)]
        out.append((v.mean(), v.std() / max(np.sqrt(len(v)), 1)))
    return np.array(out)
fig, ax = plt.subplots(1, 2, figsize=(10, 3.8), constrained_layout=True)
for key, lab, c, ls in (("ev_pur_true", "MC, truth (SimHits)", C_MC, "-"), ("ev_pur_line", "MC, distance to true lines", C_MC, ":"),
                        ("ev_pur_line", "data, distance to TPCReco lines", C_DATA, "-")):
    X = M if lab.startswith("MC") else D
    b = binned(X, key)
    ax[0].errorbar(xc, b[:, 0], b[:, 1], color=c, ls=ls, marker="o", ms=4, lw=2, label=lab)
    b = binned(X, key.replace("pur_true", "pur_true_keep").replace("pur_line", "pur_line_keep"))
    ax[1].errorbar(xc, b[:, 0], b[:, 1], color=c, ls=ls, marker="o", ms=4, lw=2, label=lab)
for a_, t in zip(ax, ("all triplet candidates", "after charge solving (NNLS per time cell)")):
    a_.set_xlabel(r"$|\cos\theta_z|$ of the $\alpha$ track (0 = parallel to the anode)"); a_.set_ylim(0, 1.02)
    a_.set_title(t, fontsize=10); a_.set_ylabel("spacepoint purity (fraction within 3 mm)")
ax[0].legend(frameon=False, loc="lower right")
fig.savefig(f"{B}/fig/sp_purity_vs_angle.png", dpi=150); plt.close(fig)

# ---- 2. SPs per event vs angle ----------------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(5.2, 3.6), constrained_layout=True)
for X, c, lab in ((M, C_MC, "MC"), (D, C_DATA, "data")):
    med = [np.median(X["ev_nsp"][(X["ev_a_cosz"] >= lo) & (X["ev_a_cosz"] < hi)]) for lo, hi in zip(bins[:-1], bins[1:])]
    medk = [np.median(X["ev_nkeep"][(X["ev_a_cosz"] >= lo) & (X["ev_a_cosz"] < hi)]) for lo, hi in zip(bins[:-1], bins[1:])]
    ax.plot(xc, med, color=c, marker="o", lw=2, label=f"{lab}: all candidates")
    ax.plot(xc, medk, color=c, marker="s", lw=2, ls=":", label=f"{lab}: after charge solving")
ax.set_yscale("log"); ax.set_xlabel(r"$|\cos\theta_z|$ of the $\alpha$ track"); ax.set_ylabel("spacepoints per event (median)")
ax.legend(frameon=False, fontsize=8)
fig.savefig(f"{B}/fig/sp_count_vs_angle.png", dpi=150); plt.close(fig)

# ---- 3. distance to the line, MC vs data, steep / flat ---------------------------------------------------------
fig, ax = plt.subplots(1, 2, figsize=(10, 3.6), constrained_layout=True)
for a_, (lo, hi, t) in zip(ax, ((0.5, 1.01, r"steep $\alpha$ ($|\cos\theta_z|>0.5$)"), (0, 0.2, r"flat $\alpha$ ($|\cos\theta_z|<0.2$)"))):
    for X, c, lab in ((M, C_MC, "MC (true lines)"), (D, C_DATA, "data (TPCReco lines)")):
        s = (X["sp_a_cosz"] >= lo) & (X["sp_a_cosz"] < hi)
        a_.hist(np.clip(X["sp_dline"][s], 0, 39.9), bins=np.arange(0, 40.5, 0.5), density=True, histtype="step", lw=2, color=c, label=lab)
    a_.set_yscale("log"); a_.axvline(3, color="#888", lw=1, ls="--"); a_.set_title(t, fontsize=10)
    a_.set_xlabel("spacepoint distance to the track lines [mm] (last bin: overflow)"); a_.set_ylabel("density")
ax[0].legend(frameon=False)
fig.savefig(f"{B}/fig/sp_dline_mc_data.png", dpi=150); plt.close(fig)

# ---- 4. charge consistency, real vs ghost (MC) and data -------------------------------------------------------
fig, ax = plt.subplots(figsize=(5.2, 3.6), constrained_layout=True)
r = M["sp_dtrue"] < 3
hb = np.linspace(0, 1.42, 60)
ax.hist(M["sp_qcons"][r], hb, density=True, histtype="step", lw=2, color=C_MC, label="MC real (< 3 mm)")
ax.hist(M["sp_qcons"][~r], hb, density=True, histtype="step", lw=2, color="#7a7a7a", label="MC ghost")
ax.hist(D["sp_qcons"], hb, density=True, histtype="step", lw=2, color=C_DATA, ls=":", label="data (all)")
ax.set_xlabel("pixel charge spread over U, V, W (std/mean, gain corrected)"); ax.set_ylabel("density"); ax.legend(frameon=False)
fig.savefig(f"{B}/fig/sp_qcons.png", dpi=150); plt.close(fig)

# ---- 5. event displays ------------------------------------------------------------------------------------------
def event(kind, src, i):
    if kind == "mc":
        T = dict(np.load(f"{src}_truth.npz")); m = T["trk_ev"] == i
        img = np.asarray(np.load(f"{src}_img.npy", mmap_mode="r")[i], float)
        segs = list(zip(T["trk_start"][m], T["trk_stop"][m]))
    else:
        k = int(src); img = np.asarray(np.load(f"{ss.CR}/mcdata/data/img_{k}.npy", mmap_mode="r")[i], float)
        r = dict(np.load(f"{ss.CR}/mcdata/data/rows_{k}.npz", allow_pickle=True))
        V = np.array([r["xVtx"][i], r["yVtx"][i], r["zVtx"][i]]); sh = np.array([0, 0, ss.SHIFT_MM])
        segs = [(V - sh, np.array([r["xAlphaEnd"][i], r["yAlphaEnd"][i], r["zAlphaEnd"][i]]) - sh),
                (V - sh, np.array([r["xCarbonEnd"][i], r["yCarbonEnd"][i], r["zCarbonEnd"][i]]) - sh)]
    Dimg, H = sp.hits(img); R = sp.spacepoints(H)
    S = np.stack([R["x"], R["y"], R["z"]], 1)
    w = ss.solve(R, H); keep = ss.keep_mask(R, w)
    return img, S, keep, ss.line_dist(S, segs), segs


def pick(X, kind, lo, hi, q):
    """event with |cos| in [lo,hi) at the q-quantile of pur_line."""
    m = np.where((X["ev_a_cosz"] >= lo) & (X["ev_a_cosz"] < hi))[0]
    v = X["ev_pur_line"][m]; j = m[np.argsort(v)[int(q * (len(m) - 1))]]
    return j


def file_of(X, j, nfiles, kind):
    # sp_*.npz are concatenated in file order; recover (file, event index) from ev_i resets
    starts = np.r_[0, np.where(np.diff(X["ev_i"]) < 0)[0] + 1]
    f = np.searchsorted(starts, j, side="right") - 1
    return f, int(X["ev_i"][j])


cases = [("mc", M, 0.7, 1.01, 0.5, "MC, steep"), ("mc", M, 0.0, 0.1, 0.5, "MC, flat"),
         ("data", D, 0.7, 1.01, 0.5, "data, steep"), ("data", D, 0.0, 0.1, 0.5, "data, flat")]
fig, ax = plt.subplots(4, 4, figsize=(15, 14), constrained_layout=True)
for row, (kind, X, lo, hi, q, title) in enumerate(cases):
    j = pick(X, kind, lo, hi, q); f, i = file_of(X, j, 0, kind)
    src = f"{B}/lab/tc_{f}" if kind == "mc" else str(f)
    img, S, keep, dl, segs = event(kind, src, i)
    for d in range(3):
        a_ = ax[row, d]
        im = img[d]; nz = np.nonzero(im.max(1) > 60)[0]; nc = np.nonzero(im.max(0) > 60)[0]
        if len(nz) and len(nc):
            a_.imshow(im[max(nz.min() - 5, 0):nz.max() + 6, max(nc.min() - 10, 0):nc.max() + 11], aspect="auto", origin="lower",
                      cmap="Greys", vmin=0, vmax=np.percentile(im[im > 60], 99) if (im > 60).any() else 1,
                      extent=(max(nc.min() - 10, 0) - .5, nc.max() + 10.5, max(nz.min() - 5, 0) - .5, nz.max() + 5.5))
        a_.set_title(f"{title}: {'UVW'[d]} plane (raw)", fontsize=9); a_.set_xlabel("time cell"); a_.set_ylabel("strip"); a_.grid(False)
    a_ = ax[row, 3]
    g = dl >= 3
    a_.scatter(S[g & ~keep, 0], S[g & ~keep, 1], s=2, c=C_GHOST, label=f"> 3 mm from line ({g.sum()})")
    a_.scatter(S[~g, 0], S[~g, 1], s=2, c=C_REAL, label=f"< 3 mm ({(~g).sum()})")
    a_.scatter(S[g & keep, 0], S[g & keep, 1], s=4, c=C_DATA, label=f"> 3 mm, kept by NNLS ({(g & keep).sum()})")
    for A, Bp in segs:
        a_.plot([A[0], Bp[0]], [A[1], Bp[1]], color="k", lw=1.5)
    a_.set_aspect("equal", adjustable="datalim"); a_.set_xlabel("x [mm]"); a_.set_ylabel("y [mm]")
    a_.set_title(f"spacepoints in x-y, line purity {np.mean(~g):.2f}", fontsize=9); a_.legend(frameon=False, fontsize=7, markerscale=3)
fig.savefig(f"{B}/fig/sp_event_displays.png", dpi=110); plt.close(fig)
print("figures done")
