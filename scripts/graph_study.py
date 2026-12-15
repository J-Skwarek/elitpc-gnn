"""Graph-construction study: node definition x planar edge method x spacepoint handling.

  graph_study.py mc  <out.npz> [nev]       (labelled MC, lab/tc_0, stratified in |cos theta_z|)
  graph_study.py data <out.npz> [nev]      (real data, img_0..9: the largest-SP events + a random sample)

Node definitions (per plane, on the common-mode-subtracted, deconvolved image; hits from sp_tools.hits):
  f = time rebinning factor: a coarse hit = (strip, cell // f) containing >= 1 pixel hit; charge = sum, time = q-weighted.
  f = 1 (pixels, 0.2 mm), 2 (0.4 mm), 5 (1.0 mm ~ sigma_L)
Planar edge methods, in physical (u, z) mm:
  grid   8-neighbour lattice of the (strip, time-bin) grid ("geometric": adjacency in the readout)
  knnK   k nearest neighbours (K = 8, 16) in (u, z) mm  [isotropic]
  knnKs  same, with z scaled so one time bin = one strip pitch  [anisotropic-aware]
  rad    radius graph, r = 2 strips in scaled space
  del    Delaunay triangulation in scaled space (NuGraph default)
Per plane / per method: edges per node, edge purity (both hits carry the same true track, signal hits only),
track fragmentation (fraction of a track's hits outside its largest connected component), hop distance across the
alpha track (BFS eccentricity from the hit nearest the vertex), build time.
Spacepoints per f: candidates, NNLS-kept, and coverage/purity (MC).
"""
import sys, os, time, numpy as np
from scipy.spatial import cKDTree, Delaunay
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components, shortest_path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sp_tools as sp
import sp_study as ss

B = "/home/jovyan/TPCReco/claude_results/ml_gnn"
FS = (1, 2, 5)
CELL = float(sp.ZC[1] - sp.ZC[0])   # mm per time cell (0.2 at 130 mbar / 1764 V)


def coarse(H, D, lab, f):
    """pixel hits -> coarse hits (strip, bin); returns per plane dict(k, b, q, t, u, z, lab)."""
    out = []
    for d in range(3):
        k, c, q = H[d]
        b = c // f
        key = k * 1024 + b
        uk, inv = np.unique(key, return_inverse=True)
        Q = np.bincount(inv, q); T = np.bincount(inv, q * c) / np.maximum(Q, 1e-9)
        L = np.full(len(uk), -1, int)
        if lab is not None:   # label of the highest-charge pixel in the bin
            o = np.lexsort((-q, inv)); first = o[np.r_[0, np.where(np.diff(inv[o]))[0] + 1]]
            L[inv[first]] = lab[d][k[first], c[first]]
        kk, bb = uk // 1024, uk % 1024
        out.append(dict(k=kk, b=bb, q=Q, t=T, u=sp.POS[d][kk], z=np.interp(T, np.arange(512), sp.ZC), lab=L))
    return out


def edges(h, method, f):
    n = len(h["k"])
    if n < 4:
        return np.zeros((2, 0), int)
    zs = 1.5 / (f * CELL)          # scale z so that one time bin ~ one strip pitch
    P = np.stack([h["u"], h["z"]], 1)
    Ps = np.stack([h["u"], h["z"] * zs], 1)
    if method == "grid":
        idx = {(a, b): i for i, (a, b) in enumerate(zip(h["k"], h["b"]))}
        e = [(i, idx[(a + da, b + db)]) for i, (a, b) in enumerate(zip(h["k"], h["b"]))
             for da in (-1, 0, 1) for db in (-1, 0, 1) if (da or db) and (a + da, b + db) in idx]
        return np.array(e).T if e else np.zeros((2, 0), int)
    if method.startswith("knn"):
        K = int(method[3:].rstrip("s")); X = Ps if method.endswith("s") else P
        _, j = cKDTree(X).query(X, min(K + 1, n))
        i = np.repeat(np.arange(n), j.shape[1] - 1)
        return np.stack([i, j[:, 1:].ravel()])
    if method == "rad":
        pr = cKDTree(Ps).query_pairs(2 * 1.5 + 1e-6, output_type="ndarray")
        return np.concatenate([pr.T, pr.T[::-1]], 1)
    if method == "del":
        try:
            tri = Delaunay(Ps + 1e-6 * np.random.default_rng(0).standard_normal(Ps.shape)).simplices
        except Exception:
            return np.zeros((2, 0), int)
        e = np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]])
        e = np.unique(np.sort(e, 1), axis=0)
        return np.concatenate([e.T, e.T[::-1]], 1)


METHODS = ("grid", "knn8", "knn16", "knn8s", "knn16s", "rad", "del")


def graph_metrics(h, e, vtx_uz):
    n = len(h["k"])
    r = dict(n=n, e=e.shape[1])
    L = h["lab"]
    sig = (L[e[0]] >= 0) & (L[e[1]] >= 0)
    r["epur"] = float((L[e[0]][sig] == L[e[1]][sig]).mean()) if sig.any() else np.nan
    A = coo_matrix((np.ones(e.shape[1]), (e[0], e[1])), shape=(n, n)).tocsr()
    A = A + A.T
    frag, hops = [], np.nan
    for t in np.unique(L[L >= 0]):
        m = np.where(L == t)[0]
        if len(m) < 3:
            continue
        nc, cl = connected_components(A[m][:, m], directed=False)
        frag.append(1 - np.bincount(cl, h["q"][m]).max() / h["q"][m].sum())
        if t == 0 and vtx_uz is not None:      # alpha: hops from the hit nearest the vertex to the farthest reachable hit
            s = np.argmin(np.hypot(h["u"][m] - vtx_uz[0], h["z"][m] - vtx_uz[1]))
            dist = shortest_path(A[m][:, m], unweighted=True, indices=s, directed=False)
            hops = float(dist[np.isfinite(dist)].max())
    r["frag"] = float(np.mean(frag)) if frag else np.nan
    r["hops_a"] = hops
    return r


def sp_metrics(Hc, P_true):
    """spacepoints from coarse hits: same triplet rule in each time bin."""
    Hs = [(h["k"], h["b"], h["q"]) for h in Hc]
    R = sp.spacepoints(Hs)
    n = len(R["cell"])
    if not n:
        return dict(nsp=0, nkeep=0, pur=np.nan, cov=np.nan, max_per_bin=0)
    w = ss.solve(R, Hs); keep = ss.keep_mask(R, w)
    out = dict(nsp=n, nkeep=int(keep.sum()), max_per_bin=int(np.bincount(R["cell"]).max()))
    if P_true is not None:
        S = np.stack([R["x"], R["y"], np.zeros(n)], 1)
        # z of a bin: q-weighted time of the U hit used
        tU = dict(zip(zip(Hc[0]["k"], Hc[0]["b"]), Hc[0]["z"]))
        S[:, 2] = [tU[(a, b)] for a, b in zip(R["kU"], R["cell"])]
        dt = cKDTree(P_true).query(S)[0]
        out["pur"] = float((dt < 3).mean()); out["pur_keep"] = float((dt[keep] < 3).mean()) if keep.any() else np.nan
        out["cov"] = float((cKDTree(S).query(P_true)[0] < 3).mean())
    return out


def run_event(img, lab, truth):
    t0 = time.time()
    Dimg, H = sp.hits(img)
    res = {}
    vtx = truth["vtx"] if truth is not None else None
    for f in FS:
        Hc = coarse(H, Dimg, lab, f)
        for h in Hc:
            h["f"] = f
        for d in range(3):
            vuz = (sp.PV[d] @ vtx[:2], vtx[2]) if vtx is not None else None
            for m in METHODS:
                if lab is None and m not in ("grid", "knn16s", "del"):
                    continue
                t1 = time.time(); e = edges(Hc[d], m, f); dt = time.time() - t1
                gm = graph_metrics(Hc[d], e, vuz) if lab is not None else dict(n=len(Hc[d]["k"]), e=e.shape[1])
                gm["t"] = dt
                for k, v in gm.items():
                    res[f"f{f}_{m}_{'UVW'[d]}_{k}"] = v
        for k, v in sp_metrics(Hc, truth["P"] if truth is not None else None).items():
            res[f"f{f}_sp_{k}"] = v
    res["time"] = time.time() - t0
    return res


def main():
    kind, out = sys.argv[1], sys.argv[2]
    nev = int(sys.argv[3]) if len(sys.argv) > 3 else 200
    rng = np.random.default_rng(5)
    rows = []
    if kind == "mc":
        src = f"{B}/lab/tc_0"
        T = dict(np.load(f"{src}_truth.npz"))
        E = dict(np.load(f"{B}/sp/mc_0.npz"))
        I = np.load(f"{src}_img.npy", mmap_mode="r"); LB = np.load(f"{src}_lab.npy", mmap_mode="r")
        # stratified: equal numbers per |cos| bin, plus the 10 largest-SP events
        bins = [0, 0.1, 0.2, 0.3, 0.5, 0.7, 1.01]
        pick = list(E["ev_i"][np.argsort(-E["ev_nsp"])[:10]])
        for lo, hi in zip(bins[:-1], bins[1:]):
            m = E["ev_i"][(E["ev_a_cosz"] >= lo) & (E["ev_a_cosz"] < hi)]
            pick += list(rng.choice(m, min(len(m), nev // 6), replace=False))
        for i in pick:
            i = int(i); m = T["hit_ev"] == i
            tr = dict(vtx=T["vtx"][i], P=T["hit_pos"][m].astype(float))
            r = run_event(np.asarray(I[i], float), np.asarray(LB[i]), tr)
            r["a_cosz"] = float(E["ev_a_cosz"][E["ev_i"] == i][0]); r["nsp_pix"] = int(E["ev_nsp"][E["ev_i"] == i][0]); r["i"] = i
            rows.append(r); print(len(rows), i, f"{r['time']:.1f}s", flush=True)
    else:
        allE = []
        for k in range(10):
            E = dict(np.load(f"{B}/sp/data_{k}.npz"))
            allE += [(int(n), k, int(i), float(c)) for n, i, c in zip(E["ev_nsp"], E["ev_i"], E["ev_a_cosz"])]
        allE.sort(reverse=True)
        pick = allE[:20] + [allE[j] for j in rng.choice(np.arange(20, len(allE)), nev - 20, replace=False)]
        for n, k, i, c in pick:
            img = np.asarray(np.load(f"{ss.CR}/mcdata/data/img_{k}.npy", mmap_mode="r")[i], float)
            r = run_event(img, None, None); r["a_cosz"] = c; r["nsp_pix"] = n; r["i"] = i; r["fileidx"] = k
            rows.append(r); print(len(rows), k, i, n, f"{r['time']:.1f}s", flush=True)
    keys = sorted(set().union(*[r.keys() for r in rows]))
    np.savez(out, **{k: np.array([r.get(k, np.nan) for r in rows], float) for k in keys})
    print("done", out)


if __name__ == "__main__":
    main()
