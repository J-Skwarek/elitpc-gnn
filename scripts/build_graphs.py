"""Build GNN graphs from labelled MC (lab/tc_<k>_*), for the events in quality/clean_mc.npz keep_seg (or all, for
files without a quality pass: the EMPTY/NOISE cut is applied here).

  build_graphs.py <k> <variant> <out.pkl> [prefix: tc | tg]    variant 0 = stored observed image; v >= 1 = true signal + a different
                                               real noise event (noise augmentation; seed from (k, i, v))
Graph (absolute coordinates; the loader makes them relative = translation invariance):
  hits: 1 mm time bins (5 cells), all three planes, after common-mode subtraction + deconvolution + threshold
     h_plane (0,1,2), h_u [mm], h_z [mm, charge-weighted], h_q [ADC, deconvolved], h_npix, h_cls (class of the
     highest-charge pixel: 0 no signal/noise, 1 primary alpha, 2 12C, 3 alpha from 8Be), h_trk (track index, -1)
  planar edges: Delaunay per plane in (u, z * 1.5 mm / 1 mm-bin) -> e_pl (2, E), both directions
  spacepoints: triplets per 1 mm bin, kept after the sparse non-negative charge solve
     s_xyz [mm], s_q (3, gain-corrected), s_w (solver weight), s_res [mm], s_hit (3 hit indices U, V, W)
     truth: s_d (distance to the nearest SimHit [mm]), s_trk (its track), s_cls (class of that track)
  event: rt, vtx (3), trk_stop (n, 3), trk_pid (n)
"""
import sys, os, pickle, numpy as np
from scipy.spatial import cKDTree
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sp_tools as sp
import sp_study as ss
import graph_study as gs

B = "/home/jovyan/TPCReco/claude_results/ml_gnn"
F = 5
NOISE = None
KOFF = {"tc": 0, "tg": 100, "g190": 200, "tgg": 300}


def track_class(pid, k):
    return 1 if k == 0 else (2 if pid == 2 else 3)


def build(img, lab, T, i):
    D, H = sp.hits(img)
    Hc = gs.coarse(H, D, lab, F)
    m = T["trk_ev"] == i
    pids, stops = T["trk_pid"][m], T["trk_stop"][m]
    off = np.cumsum([0] + [len(h["k"]) for h in Hc])
    g = dict(h_plane=np.concatenate([np.full(len(h["k"]), d, np.int8) for d, h in enumerate(Hc)]),
             h_u=np.concatenate([h["u"] for h in Hc]).astype(np.float32),
             h_z=np.concatenate([h["z"] for h in Hc]).astype(np.float32),
             h_q=np.concatenate([h["q"] for h in Hc]).astype(np.float32))
    npix = []
    for d, h in enumerate(Hc):
        b = H[d][0] * 1024 + H[d][1] // F
        uk, cnt = np.unique(b, return_counts=True)
        npix.append(cnt[np.searchsorted(uk, h["k"] * 1024 + h["b"])])
    g["h_npix"] = np.concatenate(npix).astype(np.int16)
    trk = np.concatenate([h["lab"] for h in Hc]).astype(np.int16)
    g["h_trk"] = trk
    g["h_cls"] = np.array([0 if t < 0 else track_class(pids[t], t) for t in trk], np.int8)
    e = []
    for d, h in enumerate(Hc):
        h["f"] = F
        ed = gs.edges(h, "del", F)
        if ed.shape[1]:
            e.append(ed + off[d])
    g["e_pl"] = (np.concatenate(e, 1) if e else np.zeros((2, 0), int)).astype(np.int32)
    Hs = [(h["k"], h["b"], h["q"]) for h in Hc]
    R = sp.spacepoints(Hs)
    if len(R["cell"]):
        w = ss.solve(R, Hs); keep = ss.keep_mask(R, w)
    else:
        keep = np.zeros(0, bool); w = np.zeros(0)
    idx = []
    for d, key in enumerate(("kU", "kV", "kW")):
        lut = {(a, b): j for j, (a, b) in enumerate(zip(Hc[d]["k"], Hc[d]["b"]))}
        idx.append(np.array([lut[(a, b)] for a, b in zip(R[key][keep], R["cell"][keep])], int) + off[d])
    s_hit = np.stack(idx, 1) if keep.any() else np.zeros((0, 3), int)
    s_z = g["h_z"][s_hit].mean(1) if len(s_hit) else np.zeros(0)
    g["s_xyz"] = np.stack([R["x"][keep], R["y"][keep], s_z], 1).astype(np.float32) if keep.any() else np.zeros((0, 3), np.float32)
    g["s_q"] = (np.stack([R["qU"][keep], R["qV"][keep], R["qW"][keep]], 1) / sp.GAIN).astype(np.float32) if keep.any() else np.zeros((0, 3), np.float32)
    g["s_w"] = w[keep].astype(np.float32); g["s_res"] = R["res"][keep].astype(np.float32) if keep.any() else np.zeros(0, np.float32)
    g["s_hit"] = s_hit.astype(np.int32)
    hm = T["hit_ev"] == i
    P, HT = T["hit_pos"][hm].astype(float), T["hit_trk"][hm]
    if len(s_hit) and len(P):
        dd, jj = cKDTree(P).query(g["s_xyz"])
        g["s_d"] = dd.astype(np.float32); g["s_trk"] = HT[jj].astype(np.int16)
        g["s_cls"] = np.array([track_class(pids[t], t) for t in HT[jj]], np.int8)
    else:
        g["s_d"] = np.zeros(len(s_hit), np.float32); g["s_trk"] = np.zeros(len(s_hit), np.int16); g["s_cls"] = np.zeros(len(s_hit), np.int8)
    g.update(rt=int(T["rt"][i]), vtx=T["vtx"][i].astype(np.float32), trk_stop=stops.astype(np.float32), trk_pid=pids.astype(np.int8))
    return g


def main():
    global NOISE
    k, v, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
    prefix = sys.argv[4] if len(sys.argv) > 4 else "tc"      # tc = v0 training MC, tg = v1 (flat Egamma, straggling)
    kid = k + KOFF.get(prefix, 0)                              # file id in g["src"] (unique across samples, sets the split)
    src = f"{B}/lab/{prefix}_{k}"
    T = dict(np.load(f"{src}_truth.npz"))
    I = np.load(f"{src}_img.npy" if v == 0 else f"{src}_sig.npy", mmap_mode="r")
    LB = np.load(f"{src}_lab.npy", mmap_mode="r")
    cq = f"{B}/quality/clean_mc.npz"
    ev = None
    if os.path.exists(cq) and prefix == "tc":
        C = dict(np.load(cq)); sel = C["fidx"] == k
        if sel.any():
            ev = C["i"][sel][C["keep_seg"][sel]]
    if ev is None:
        ev = np.arange(len(T["rt"]))
    if v > 0:
        import glob
        NOISE = [np.load(f, mmap_mode="r") for f in sorted(glob.glob(f"{ss.CR}/mcdata/data/noise_*.npy"))]
        NOISE = [(n, j) for n in NOISE for j in range(len(n))]
    res = []
    for i in ev:
        i = int(i)
        img = np.asarray(I[i], float)
        if v > 0:
            rng = np.random.default_rng(1000003 * k + 101 * i + v)
            n_, j_ = NOISE[rng.integers(len(NOISE))]
            img = img + np.asarray(n_[j_], float).sum(axis=0)
        try:
            g = build(img, np.asarray(LB[i]), T, i)
        except IndexError:                 # a plane without any hit (track outside the readout, empty event)
            continue
        if len(g["s_xyz"]) < 50 or min(np.bincount(g["h_plane"], minlength=3)) < 6:   # EMPTY (1 mm bins: ~5 pixels per hit)
            continue
        if g["h_q"][g["h_cls"] == 0].sum() > 0.2 * g["h_q"].sum():                      # NOISE-dominated
            continue
        m = T["trk_ev"] == i
        g["contained"] = bool(all(ss.inside(P_) for P_ in [*T["trk_start"][m], *T["trk_stop"][m]]))
        g["src"] = (kid, i, v)
        res.append(g)
    pickle.dump(res, open(out, "wb"), protocol=4)
    print("done", out, len(res), "of", len(ev))


if __name__ == "__main__":
    main()
