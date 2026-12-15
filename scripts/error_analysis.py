"""Error analysis of a trained GNN on labelled MC graphs (+ domain-shift indicators on data).

  error_analysis.py <run> <dataset preset> [gpu]   -> prints tables, writes fig/err/<run>_<dataset>_*.png and
                                                      infer/err_<run>_<dataset>.npz

Per event (contained 16O(g,a)12C, truth from the graph):
  * errors of vertex / alpha end / 12C end; alpha end split into along-track and transverse parts
  * binned in |cos theta_z| of the alpha (flat tracks = in the drift plane), alpha length, number of SPs
  * alternative event estimators from the SAME per-SP outputs (no retraining):
      E0  current: weights (p_real p_cls)^2, mean of (SP + predicted offset)
      E1  E0 weights / (1 + |predicted offset| / 5 mm)^2  -> favour SPs close to the point
      E2  weighted median (per coordinate) with E0 weights
      O1  oracle: E0 using only truly-real SPs       (ghost contamination)
      O2  oracle: true-class weights on truly-real SPs (class confusion)
"""
import sys, os, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gnn_model as gm, gnn_datasets as gd
B = "/home/jovyan/TPCReco/claude_results/ml_gnn"
rob = lambda x: 0.7413 * np.subtract(*np.nanpercentile(x, [75, 25])) if len(x) else np.nan


@torch.no_grad()
def raw(model, G, budget=400000):
    """per graph: dict(xyz, p, pc, off, hp) in the detector frame (SP arrays) + hit class probabilities."""
    dev = next(model.parameters()).device
    out = [None] * len(G)
    ok = [j for j, g in enumerate(G) if "s_xyz" in g and not g.get("skip", False)]
    Gok = [G[j] for j in ok]
    for bl in gm.batches(Gok, budget, False):
        F = [gm.featurize(Gok[j]) for j in bl]
        b = gm.to(gm.collate(F), dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            o = model(b)
        ph = torch.softmax(o[0].float(), 1).cpu().numpy(); ps = torch.sigmoid(o[1].float()).cpu().numpy()
        pc = torch.softmax(o[2].float(), 1).cpu().numpy(); so = o[3].float().cpu().numpy() * gm.OS
        h0 = s0 = 0
        for j in bl:
            g = Gok[j]; nh, ns = len(g["h_u"]), len(g["s_xyz"])
            out[ok[j]] = dict(xyz=g["s_xyz"].astype(np.float32), p=ps[s0:s0 + ns], pc=pc[s0:s0 + ns], off=so[s0:s0 + ns],
                              hp=ph[h0:h0 + nh])
            h0 += nh; s0 += ns
    return out


def wmean(w, y):
    return (w[:, None] * y).sum(0) / max(w.sum(), 1e-9)


def wmedian(w, y):
    o = np.empty(3)
    for d in range(3):
        s = np.argsort(y[:, d]); c = np.cumsum(w[s]); o[d] = y[s[np.searchsorted(c, c[-1] / 2)], d]
    return o


def estimators(R, g):
    x, p, pc, off = R["xyz"], R["p"], R["pc"], R["off"]
    real = g["s_d"] < 3.0; tcls = np.clip(g["s_cls"].astype(int) - 1, 0, 2)
    res = {}
    for name in ("E0", "E1", "E2", "O1", "O2"):
        v_w = p ** 2; a_w = (p * pc[:, 0]) ** 2; c_w = (p * pc[:, 1]) ** 2
        if name in ("O1", "O2"):
            v_w = v_w * real; a_w = a_w * real; c_w = c_w * real
        if name == "O2":
            v_w = real.astype(float); a_w = (real & (tcls == 0)).astype(float); c_w = (real & (tcls == 1)).astype(float)
        yv, ye = x + off[:, :3], x + off[:, 3:]
        if name == "E1":
            v_w = v_w / (1 + np.linalg.norm(off[:, :3], axis=1) / 5) ** 2
            a_w = a_w / (1 + np.linalg.norm(off[:, 3:], axis=1) / 5) ** 2; c_w = c_w / (1 + np.linalg.norm(off[:, 3:], axis=1) / 5) ** 2
        f = wmedian if name == "E2" else wmean
        res[name] = (f(v_w, yv), f(a_w, ye), f(c_w, ye))
    return res


def main(run, ds, gpu="0"):
    model, args = gm.load_model(run, "best", f"cuda:{gpu}")
    G, meta = gd.load_graphs(ds)
    P = gm.predict(model, G)
    Rw = raw(model, G)
    tag = f"{run}_{ds}"
    sel = (P["rt"] == 1) & P["contained"] & ~P["skip"]
    idx = np.where(sel)[0]
    tv, ta, tc = P["t_vtx"][idx], P["t_aend"][idx], P["t_cend"][idx]
    Lt = np.linalg.norm(ta - tv, axis=1); u = (ta - tv) / Lt[:, None]
    est = [estimators(Rw[j], G[j]) for j in idx]
    print(f"== {run} on {ds}: {len(idx)} contained 16O events")
    print(f"{'estimator':10s} {'vtx med':>8s} {'aend med':>9s} {'aend lon rob':>13s} {'aend trans med':>15s} {'L_a bias':>9s} {'L_a rob':>8s} {'L_a >3mm':>9s} {'cend med':>9s} {'L_C rob':>8s}")
    stats = {}
    for name in ("E0", "E1", "E2", "O1", "O2"):
        V = np.array([e[name][0] for e in est]); A = np.array([e[name][1] for e in est]); Cc = np.array([e[name][2] for e in est])
        d = A - ta; lon = (d * u).sum(1); tr = np.linalg.norm(d - lon[:, None] * u, axis=1)
        dL = np.linalg.norm(A - V, axis=1) - Lt
        dLc = np.linalg.norm(Cc - V, axis=1) - np.linalg.norm(tc - tv, axis=1)
        stats[name] = dict(dv=np.linalg.norm(V - tv, axis=1), da=np.linalg.norm(d, axis=1), lon=lon, tr=tr, dL=dL, dc=np.linalg.norm(Cc - tc, axis=1), dLc=dLc)
        print(f"{name:10s} {np.median(stats[name]['dv']):8.3f} {np.median(stats[name]['da']):9.3f} {rob(lon):13.3f} {np.median(tr):15.3f} "
              f"{np.median(dL):+9.3f} {rob(dL):8.3f} {np.mean(np.abs(dL) > 3):9.3f} {np.median(stats[name]['dc']):9.3f} {rob(dLc):8.3f}")
    s = stats["E0"]
    cz = np.abs(u[:, 2]); cb = u[:, 0]
    nsp = P["n_sp"][idx]
    ghost = np.array([np.mean(G[j]["s_d"] >= 3) for j in idx])
    print("\n-- E0 errors binned (median vertex / alpha-end error, robust sigma of along-track and length errors, tail fraction |dL|>3 mm)")
    for lab, x, edges in (("|cos theta_z|", cz, [0, .1, .2, .3, .5, .7, 1.01]), ("alpha length [mm]", Lt, [0, 15, 30, 45, 60, 80, 200]),
                          ("cos theta_beam", cb, [-1, -.6, -.2, .2, .6, 1.01]), ("ghost SP fraction", ghost, [0, .3, .5, .7, .85, 1.01])):
        print(f"  {lab}")
        for lo, hi in zip(edges[:-1], edges[1:]):
            m = (x >= lo) & (x < hi)
            if m.sum() < 10: continue
            print(f"    {lo:6.2f}-{hi:5.2f} n={m.sum():5d}  vtx {np.median(s['dv'][m]):.2f}  aend {np.median(s['da'][m]):.2f}  "
                  f"lon rob {rob(s['lon'][m]):.2f}  trans {np.median(s['tr'][m]):.2f}  L rob {rob(s['dL'][m]):.2f}  tail {np.mean(np.abs(s['dL'][m]) > 3):.3f}  cend {np.median(s['dc'][m]):.2f}")
    # tails: what goes wrong
    t = np.abs(s["dL"]) > 3
    print(f"\n-- tails |dL_alpha| > 3 mm: {t.sum()} of {len(t)} ({t.mean():.1%})")
    if t.any():
        sgn = np.sign(s["dL"][t])
        flip = np.array([np.linalg.norm(est[k]['E0'][1] - tc[k]) < np.linalg.norm(est[k]['E0'][1] - ta[k]) for k in np.where(t)[0]])
        print(f"   too short {np.mean(sgn < 0):.0%}, too long {np.mean(sgn > 0):.0%}; alpha end closer to the TRUE 12C end (swap): {flip.mean():.0%}")
        print(f"   median |cos z| tails {np.median(cz[t]):.2f} vs all {np.median(cz):.2f}; median length tails {np.median(Lt[t]):.1f} vs {np.median(Lt):.1f}; "
              f"ghost frac {np.median(ghost[t]):.2f} vs {np.median(ghost):.2f}")
        # class confusion of real SPs in tail events: charge share of true-alpha SPs predicted 12C and vice versa
        conf = []
        for k in np.where(t)[0]:
            j = idx[k]; g = G[j]; R = Rw[j]; real = g["s_d"] < 3; tcl = np.clip(g["s_cls"].astype(int) - 1, 0, 2)
            pa = R["pc"].argmax(1); q = np.clip(g["s_q"], 0, None).sum(1)
            m = real & (tcl == 0); conf.append((q[m] * (pa[m] != 0)).sum() / max(q[m].sum(), 1e-9))
        conf_all = []
        for k in range(len(idx)):
            j = idx[k]; g = G[j]; R = Rw[j]; real = g["s_d"] < 3; tcl = np.clip(g["s_cls"].astype(int) - 1, 0, 2)
            pa = R["pc"].argmax(1); q = np.clip(g["s_q"], 0, None).sum(1); m = real & (tcl == 0)
            conf_all.append((q[m] * (pa[m] != 0)).sum() / max(q[m].sum(), 1e-9))
        print(f"   alpha-SP charge given a wrong class: tails median {np.median(conf):.3f}, all events {np.median(conf_all):.3f}")
    np.savez(f"{B}/infer/err_{tag}.npz", idx=idx, cz=cz, Lt=Lt, cb=cb, ghost=ghost, **{f"{n}_{k}": v for n, d in stats.items() for k, v in d.items()})
    # plot: error vs |cos z| and alpha length
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    os.makedirs(f"{B}/fig/err", exist_ok=True)
    fig, ax = plt.subplots(1, 3, figsize=(18, 5), layout="tight")
    ax[0].plot(cz, s["lon"], ".", ms=2); ax[0].set_ylim(-10, 10); ax[0].set_xlabel("|cos θ_z| (α)"); ax[0].set_ylabel("α end error along track [mm]")
    ax[1].plot(Lt, s["dL"], ".", ms=2); ax[1].set_ylim(-10, 10); ax[1].set_xlabel("true α length [mm]"); ax[1].set_ylabel("α length error [mm]")
    ax[2].plot(ghost, s["dv"], ".", ms=2); ax[2].set_yscale("log"); ax[2].set_xlabel("ghost SP fraction"); ax[2].set_ylabel("vertex error [mm]")
    fig.suptitle(f"{run} on {ds}"); fig.savefig(f"{B}/fig/err/{tag}.png", dpi=90)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else "0")
