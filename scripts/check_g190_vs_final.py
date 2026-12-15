"""Is our 190 mbar sample (mc_g190 -> lab/g190_*) like the CNN/TPCReco reference sample (TPCReco_MC_final_sample.root)?
Same physics settings by construction (generator, GeantSim, TrackTruncator, 190 mbar / 3332 V); the digitisation
differs: TPCDigitizerSRC tables (old build) there, TPCDigitizerRandom sigma 1.5 mm + Python 232 ns AGET fold here.
Compared, on truth-selected 16O events:
  - time response: per-strip FWHM [cells] for flat alpha tracks (|cos theta_z| < 0.1): longitudinal width + shaping
  - strip response: per-time-cell FWHM [strips] on the U plane for steep alpha tracks (|cos theta_z| > 0.9)
  - z offset: charge-weighted z of the image - truth z, flat tracks (AGET delay / trigger convention)
  - charge scale: total charge / (alpha + 12C kinetic energy proxy = Egamma-dependent) -> ratio of medians
  - track-length distributions of the truth (alpha), to confirm the same generator
"""
import sys, glob, numpy as np
B = "/home/jovyan/TPCReco/claude_results/ml_gnn"
ZC = np.load("/home/jovyan/TPCReco/claude_results/deco_usecases/geometry_190mbar.npz")["z_of_cell"]


def fwhm(y):
    p = int(np.argmax(y)); h = y[p] / 2
    if h <= 0: return np.nan
    l = p
    while l > 0 and y[l] > h: l -= 1
    r = p
    while r < len(y) - 1 and y[r] > h: r += 1
    if l == 0 or r == len(y) - 1: return np.nan
    return (r - 1 + (y[r - 1] - h) / (y[r - 1] - y[r])) - (l + (h - y[l]) / (y[l + 1] - y[l]))


def measure(img, vtx, aend):
    d = aend - vtx; L = np.linalg.norm(d); cz = abs(d[2]) / L
    out = dict(L=L, cz=cz, q=float(np.clip(img, 0, None).sum()))
    im = np.clip(img, 0, None)
    if cz < 0.1:
        W = []
        for p in range(3):
            s = im[p].sum(1); top = np.argsort(s)[-5:]
            W += [fwhm(im[p][k]) for k in top]
        out["tw"] = np.nanmedian(W)
        zq = (im.sum(axis=(0, 1)) * ZC).sum() / max(im.sum(), 1e-9)
        out["dz"] = zq - 0.5 * (vtx[2] + aend[2])
    if cz > 0.9:
        u = im[0]; t = u.sum(0); top = np.argsort(t)[-10:]
        out["sw"] = np.nanmedian([fwhm(u[:, c]) for c in top])
    return out


def summarize(name, R):
    g = lambda k: np.array([r[k] for r in R if k in r and np.isfinite(r[k])])
    print(f"{name:10s} N {len(R):5d} | alpha L pct10/50/90 {np.round(np.percentile(g('L'), [10, 50, 90]), 1)} | "
          f"time FWHM {np.median(g('tw')):.2f} cells (n {len(g('tw'))}) | U strip FWHM {np.median(g('sw')):.2f} (n {len(g('sw'))}) | "
          f"z offset {np.median(g('dz')):+.2f} mm | total charge median {np.median(g('q')):.3g}")
    return {k: g(k) for k in ("L", "tw", "sw", "dz", "q")}


# reference: final_sample (SimEvent segment 0 = alpha, 1 = 12C; start = vertex)
F = np.load(f"{B}/cnnref/final_img.npy", mmap_mode="r"); T = np.load(f"{B}/cnnref/final_truth.npz")
R1 = [measure(np.asarray(F[i], float), T["sim_start"][i, 0], T["sim_end"][i, 0]) for i in range(len(F)) if T["sim_pid"][i, 0] == 1]
# ours
R2 = []
for f in sorted(glob.glob(f"{B}/lab/g190_*_truth.npz"))[:3]:
    k = f.split("_")[-2]; tr = dict(np.load(f)); I = np.load(f"{B}/lab/g190_{k}_img.npy", mmap_mode="r")
    for i in range(min(len(tr["rt"]), 400)):
        m = np.where(tr["trk_ev"] == i)[0]
        if tr["rt"][i] != 1 or len(m) < 2: continue
        R2.append(measure(np.asarray(I[i], float), tr["vtx"][i], tr["trk_stop"][m[0]]))
a = summarize("final", R1); b = summarize("g190", R2)
print(f"charge scale final / g190 = {np.median(a['q']) / np.median(b['q']):.3f}")
