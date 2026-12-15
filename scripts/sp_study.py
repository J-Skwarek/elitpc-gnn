"""Spacepoint feasibility study: MC (per-pixel truth) and real 130 mbar / 1764 V data through the same chain.

  sp_study.py mc   <prefix> <out.npz>      (prefix -> <prefix>_img.npy, _lab.npy, _truth.npz from make_labels.py)
  sp_study.py data <k> <out.npz>           (mcdata/data/img_<k>.npy + rows_<k>.npz, TPCReco reco of the same events)

Per event: deconvolve, hits, spacepoint candidates, then a classical ghost filter (charge solving, Wire-Cell
style): in every time cell, non-negative least squares for SP charges w >= 0 so that for every hit the sum of the
w of the SPs that use it reproduces its (gain-corrected) charge, all three planes at once.  SPs with
w > WFRAC * max(w in the cell) are kept.
Truth / proxy distance of every SP:
  d_true  (MC only): 3D distance to the nearest SimHit (true ionisation point)
  d_line  (MC and data): distance to the track polyline  (MC: true start->stop of every track;
           data: TPCReco vertex->alpha end and vertex->carbon end, shifted by the AGET delay as in dz_tools)
"""
import sys, os, numpy as np
from multiprocessing import Pool
from scipy.optimize import nnls
from scipy.spatial import cKDTree
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sp_tools as sp

CR = "/home/jovyan/TPCReco/claude_results"
WFRAC = 0.05
DCUT = 3.0          # mm: "real" spacepoint
SHIFT_MM = 7.7 * 0.2    # data reco is on the RAW image: AGET delay of 7.7 cells (dz_tools.SHIFT_CELLS) at 0.2 mm/cell
SAMPLE = 0.05       # fraction of SPs kept for the per-SP sample
NCH = 5


def inside(P, m=3.0):
    ok = abs(P[2]) < -sp.ZC[0] - m
    for d in range(3):
        u = sp.PV[d] @ P[:2]
        ok &= (u > np.nanmin(sp.POS[d]) + m) & (u < np.nanmax(sp.POS[d]) - m)
    return bool(ok)


def solve(R, H):
    """charge solving per time cell; returns w per SP (same order as R)."""
    w = np.zeros(len(R["cell"]))
    if not len(w):
        return w
    q = [dict() for _ in range(3)]
    for d in range(3):
        k, c, qq = H[d]
        for a, b, v in zip(k, c, qq):
            q[d][(a, b)] = v / sp.GAIN[d]
    o = np.argsort(R["cell"], kind="stable")
    cells, start = np.unique(R["cell"][o], return_index=True)
    bounds = list(start) + [len(o)]
    for j, c in enumerate(cells):
        idx = o[bounds[j]:bounds[j + 1]]
        rows, cols, b = {}, [], []
        A_r, A_c = [], []
        for col, i in enumerate(idx):
            for d, key in enumerate(("kU", "kV", "kW")):
                h = (d, R[key][i])
                if h not in rows:
                    rows[h] = len(rows); b.append(q[d][(R[key][i], c)])
                A_r.append(rows[h]); A_c.append(col)
        if len(idx) <= 400:
            A = np.zeros((len(rows), len(idx))); A[A_r, A_c] = 1.0
        if len(idx) > 400:        # huge flat-track slices: sparse bounded least squares instead of dense NNLS
            from scipy.sparse import csr_matrix
            from scipy.optimize import lsq_linear
            As = csr_matrix((np.ones(len(A_r)), (A_r, A_c)), shape=(len(rows), len(idx)))
            w[idx] = lsq_linear(As, np.array(b), bounds=(0, np.inf), lsmr_tol="auto", max_iter=200).x
            continue
        w[idx] = nnls(A, np.array(b), maxiter=50 * len(idx))[0]
    return w


def keep_mask(R, w):
    k = np.zeros(len(w), bool)
    if not len(w):
        return k
    o = np.argsort(R["cell"], kind="stable")
    cells, start = np.unique(R["cell"][o], return_index=True)
    bounds = list(start) + [len(o)]
    for j in range(len(cells)):
        idx = o[bounds[j]:bounds[j + 1]]
        k[idx] = w[idx] > WFRAC * max(w[idx].max(), 1e-9)
    return k


def line_dist(S, segs):
    return np.min([sp.seg_dist3(S, A, B) for A, B in segs], axis=0) if len(S) else np.zeros(0)


def process(job):
    kind, src, i = job
    if kind == "mc":
        img = np.asarray(np.load(f"{src}_img.npy", mmap_mode="r")[i], dtype=float)
        lab = np.load(f"{src}_lab.npy", mmap_mode="r")[i]
        T = TRUTH[src]
        m = T["trk_ev"] == i
        if not m.any():
            return None
        starts, stops, pid = T["trk_start"][m], T["trk_stop"][m], T["trk_pid"][m]
        if not all(inside(P_) for P_ in [*starts, *stops]):
            return None
        segs = list(zip(starts, stops))
        hm = T["hit_ev"] == i
        P, E, HT = T["hit_pos"][hm].astype(float), T["hit_e"][hm].astype(float), T["hit_trk"][hm]
        a_dir = (stops[0] - starts[0]) / max(np.linalg.norm(stops[0] - starts[0]), 1e-9)
        ev = dict(rt=int(T["rt"][i]), a_cosz=abs(a_dir[2]), a_len=float(np.linalg.norm(stops[0] - starts[0])))
    else:
        img = np.asarray(DATA[src][0][i], dtype=float)
        r = DATA[src][1]
        V = np.array([r["xVtx"][i], r["yVtx"][i], r["zVtx"][i]])
        A = np.array([r["xAlphaEnd"][i], r["yAlphaEnd"][i], r["zAlphaEnd"][i]])
        C = np.array([r["xCarbonEnd"][i], r["yCarbonEnd"][i], r["zCarbonEnd"][i]])
        if not (np.all(np.isfinite([*V, *A, *C])) and inside(V) and inside(A) and inside(C)):
            return None
        sh = np.array([0, 0, SHIFT_MM])
        segs = [(V - sh, A - sh), (V - sh, C - sh)]
        a_dir = (A - V) / max(np.linalg.norm(A - V), 1e-9)
        ev = dict(rt=-1, a_cosz=abs(a_dir[2]), a_len=float(np.linalg.norm(A - V)))
    D, H = sp.hits(img)
    R = sp.spacepoints(H)
    S = np.stack([R["x"], R["y"], R["z"]], 1) if len(R["x"]) else np.zeros((0, 3))
    w = solve(R, H)
    keep = keep_mask(R, w)
    dl = line_dist(S, segs)
    ev.update(nhit=[len(h[0]) for h in H], hitq=[float(h[2].sum()) for h in H], nsp=len(S), nkeep=int(keep.sum()),
              ncell=len(np.unique(R["cell"])) if len(S) else 0,
              pur_line=float((dl < DCUT).mean()) if len(S) else np.nan,
              pur_line_keep=float((dl[keep] < DCUT).mean()) if keep.any() else np.nan)
    # fraction of hit charge used by at least one SP (all / kept), per plane
    for tag, msk in (("", np.ones(len(S), bool)), ("_keep", keep)):
        fr = []
        for d, key in enumerate(("kU", "kV", "kW")):
            k, c, q = H[d]
            used = set(zip(R[key][msk], R["cell"][msk]))
            u = np.array([(a, b) in used for a, b in zip(k, c)]) if len(k) else np.zeros(0, bool)
            fr.append(float(q[u].sum() / max(q.sum(), 1e-9)))
        ev["qused" + tag] = fr
    out_sp = None
    if kind == "mc":
        dt = cKDTree(P).query(S)[0] if len(S) else np.zeros(0)
        real = dt < DCUT
        # coverage: energy fraction of SimHits with a (kept) SP within DCUT, per track
        cov, covk = [], []
        for tag, msk in (("all", np.ones(len(S), bool)), ("keep", keep)):
            near = cKDTree(S[msk]).query(P)[0] < DCUT if msk.any() else np.zeros(len(P), bool)
            per = [float(E[(HT == t) & near].sum() / max(E[HT == t].sum(), 1e-12)) for t in range(len(segs))]
            (cov if tag == "all" else covk).append(per)
        lv = [lab[d][R[key], R["cell"]] for d, key in enumerate(("kU", "kV", "kW"))]
        same = (lv[0] == lv[1]) & (lv[1] == lv[2]) & (lv[0] >= 0)
        noise = (lv[0] < 0) | (lv[1] < 0) | (lv[2] < 0)
        ev.update(pur_true=float(real.mean()) if len(S) else np.nan,
                  pur_true_keep=float(real[keep].mean()) if keep.any() else np.nan,
                  eff_true=float(np.mean(real[keep].sum() / max(real.sum(), 1))) if len(S) else np.nan,
                  cov_a=cov[0][0], cov_rest=float(np.mean(cov[0][1:])) if len(segs) > 1 else np.nan,
                  covk_a=covk[0][0], covk_rest=float(np.mean(covk[0][1:])) if len(segs) > 1 else np.nan,
                  pid_rest=int(pid[1]) if len(pid) > 1 else -1,
                  ghost_same=float((same & ~real).sum() / max((~real).sum(), 1)),
                  ghost_noise=float((noise & ~real).sum() / max((~real).sum(), 1)),
                  real_line=float(((dl < DCUT) == real).mean()) if len(S) else np.nan)
        dist = dt
    else:
        dist = np.full(len(S), np.nan)
    rng = np.random.default_rng(i)
    pick = rng.random(len(S)) < SAMPLE
    out_sp = dict(qcons=R["qcons"][pick], w=w[pick], keep=keep[pick], dline=dl[pick], dtrue=dist[pick],
                  res=R["res"][pick], a_cosz=np.full(pick.sum(), ev["a_cosz"]))
    ev["i"] = i
    return ev, out_sp


TRUTH, DATA = {}, {}


def main():
    kind, src, out = sys.argv[1], sys.argv[2], sys.argv[3]
    if kind == "mc":
        TRUTH[src] = dict(np.load(f"{src}_truth.npz"))
        n = len(TRUTH[src]["rt"])
    else:
        k = int(src)
        DATA[src] = (np.load(f"{CR}/mcdata/data/img_{k}.npy", mmap_mode="r"), dict(np.load(f"{CR}/mcdata/data/rows_{k}.npz", allow_pickle=True)))
        n = len(DATA[src][0])
    jobs = [(kind, src, i) for i in range(n)]
    with Pool(int(os.environ.get("NPROC", "1"))) as p:
        res = [r for r in p.map(process, jobs, chunksize=8) if r is not None]
    E = {k: np.array([r[0][k] for r in res]) for k in res[0][0]}
    S = {k: np.concatenate([r[1][k] for r in res]) for k in res[0][1]}
    np.savez(out, **{"ev_" + k: v for k, v in E.items()}, **{"sp_" + k: v for k, v in S.items()})
    print("done", out, len(res), "of", n)


if __name__ == "__main__":
    main()
