"""Per-event quality features for training-data cleaning.

  quality.py mc <k> <out.npz>      labelled MC lab/tc_<k>
  quality.py data <k> <out.npz>    real data mcdata/data/img_<k>.npy

Features (image = section-summed (3,256,512), raw = before common-mode subtraction / deconvolution):
  nhit[3], q[3]              pixel hits and their deconvolved charge per plane
  nclu[3], fbig[3]           clusters (>= MINPIX) per plane, charge fraction of the largest cluster
  nsp_cand, nsp              1 mm-bin spacepoint candidates / after the sparse non-negative charge solve
  qbal                       max/min of the gain-corrected plane charges
  cell_lo, cell_hi           first / last time cell with a hit (any plane); edge = hits within 3 cells of 0 or 511
  strip_edge                 hits on the first/last 2 strips of a plane
  nsat                       raw pixels >= 3700 ADC (section sums; per-channel saturation is 3780)
  cm_max[3]                  largest per-cell median over strips of the raw image (common-mode shift) [ADC]
  cm_min[3]                  most negative per-cell median [ADC]
  rms_off[3]                 robust rms of the deconvolved image away from hits (>= 10 strips from any hit)
  ndead[3]                   existing strips that are exactly 0 in every cell (missing channels)
  maxstrip_frac[3]           fraction of existing strips with a hit in the busiest time cell (plane-wide bursts)
MC only:
  sig_in_hits                fraction of the true signal (all tracks) on pixels that are hits
  lab_noise_frac             fraction of hit charge on pixels without true signal
  ntrk, contained            number of tracks; all track starts/stops inside the active volume (3 mm margin)
  e_dep                      deposited energy (sum of SimHits) [MeV]
"""
import sys, os, numpy as np
from multiprocessing import Pool
from scipy import ndimage
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sp_tools as sp
import sp_study as ss
import graph_study as gs

B = "/home/jovyan/TPCReco/claude_results/ml_gnn"
EXIST = ~np.isnan(sp.POS)


def features(img, sig=None):
    r = {}
    raw = img
    med = np.stack([np.median(raw[d][EXIST[d]], axis=0) for d in range(3)])
    r["cm_max"] = med.max(1); r["cm_min"] = med.min(1)
    r["nsat"] = int((raw >= 3700).sum())
    r["ndead"] = np.array([int((np.abs(raw[d][EXIST[d]]).max(1) == 0).sum()) for d in range(3)])
    D, H = sp.hits(raw)
    r["nhit"] = np.array([len(h[0]) for h in H]); r["q"] = np.array([h[2].sum() for h in H])
    nclu, fbig, rms, msf = [], [], [], []
    for d in range(3):
        m = np.zeros((256, 512), bool); m[H[d][0], H[d][1]] = True
        lab, n = ndimage.label(m, structure=np.ones((3, 3)))
        nclu.append(n)
        fbig.append(ndimage.sum(D[d], lab, range(1, n + 1)).max() / max(H[d][2].sum(), 1e-9) if n else 0.0)
        far = EXIST[d].copy()
        if len(H[d][0]):
            hs = np.unique(H[d][0])
            near = np.zeros(256, bool)
            for s in hs:
                near[max(s - 10, 0):s + 11] = True
            far &= ~near
        x = D[d][far]
        rms.append(1.4826 * np.median(np.abs(x - np.median(x))) if x.size else np.nan)
        msf.append(np.bincount(H[d][1], minlength=512).max() / EXIST[d].sum() if len(H[d][1]) else 0.0)
    r["nclu"], r["fbig"], r["rms_off"], r["maxstrip_frac"] = np.array(nclu), np.array(fbig), np.array(rms), np.array(msf)
    qc = r["q"] / sp.GAIN
    r["qbal"] = qc.max() / max(qc.min(), 1e-9)
    cells = np.concatenate([h[1] for h in H])
    r["cell_lo"] = int(cells.min()) if len(cells) else -1; r["cell_hi"] = int(cells.max()) if len(cells) else -1
    r["strip_edge"] = int(sum(((h[0] <= np.where(EXIST[d])[0].min() + 1) | (h[0] >= np.where(EXIST[d])[0].max() - 1)).sum()
                              for d, h in enumerate(H)))
    Hc = gs.coarse(H, D, None, 5); Hs = [(h["k"], h["b"], h["q"]) for h in Hc]
    R = sp.spacepoints(Hs)
    r["nsp_cand"] = len(R["cell"])
    r["nsp"] = int(ss.keep_mask(R, ss.solve(R, Hs)).sum()) if len(R["cell"]) else 0
    if sig is not None:
        sig = np.asarray(sig, float)
        hm = np.zeros_like(sig, bool)
        for d in range(3):
            hm[d][H[d][0], H[d][1]] = True
        r["sig_in_hits"] = sig[hm].sum() / max(sig.sum(), 1e-9)
        qn = sum(H[d][2][sig[d][H[d][0], H[d][1]] < 1].sum() for d in range(3))
        r["lab_noise_frac"] = qn / max(r["q"].sum(), 1e-9)
    return r


def job(a):
    kind, k, i = a
    if kind == "mc":
        src = f"{B}/lab/tc_{k}"
        img = np.asarray(np.load(f"{src}_img.npy", mmap_mode="r")[i], float)
        r = features(img, np.load(f"{src}_sig.npy", mmap_mode="r")[i])
        T = TR[k]; m = T["trk_ev"] == i
        r["ntrk"] = int(m.sum()); r["e_dep"] = float(T["hit_e"][T["hit_ev"] == i].sum())
        r["contained"] = bool(m.any() and all(ss.inside(P) for P in [*T["trk_start"][m], *T["trk_stop"][m]]))
        r["rt"] = int(T["rt"][i])
    else:
        img = np.asarray(np.load(f"{ss.CR}/mcdata/data/img_{k}.npy", mmap_mode="r")[i], float)
        r = features(img)
    r["i"] = i
    return r


TR = {}


def main():
    kind, k, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    if kind == "mc":
        TR[k] = dict(np.load(f"{B}/lab/tc_{k}_truth.npz")); n = len(TR[k]["rt"])
    else:
        n = len(np.load(f"{ss.CR}/mcdata/data/img_{k}.npy", mmap_mode="r"))
    with Pool(int(os.environ.get("NPROC", "5"))) as p:
        R = p.map(job, [(kind, k, i) for i in range(n)], chunksize=4)
    np.savez(out, **{key: np.array([r[key] for r in R]) for key in R[0]})
    print("done", out, n)


if __name__ == "__main__":
    main()
