"""Plan A of error_analysis/REPORT.md: better event estimators from the SAME per-spacepoint outputs (no retraining).

Each SP votes for the vertex (SP + predicted vertex offset) and for its own track end (SP + predicted end offset).
  E0   as trained: weighted mean, weights p_real^2 (vertex), (p_real p_class)^2 (ends)
  A1   local weighting: weights / (1 + |offset| / s)^2, s = 5 mm (vertex), 3 mm (ends)
  A1M  A1 weights, but the estimate is the densest MODE of the votes (weighted mean-shift, Gaussian kernel h)
       instead of their mean: a group of confidently mis-classified SPs (e.g. a 12C labelled alpha) no longer pulls
       the estimate, it forms its own, weaker mode
  A1MC A1M + 12C fallback: if the event has no 12C-class SPs but is not 8Be-like (8Be share < 0.2), the 12C end is
       the strongest alpha-vote mode within 25 mm of the vertex other than the alpha end (the mis-labelled 12C)
Topology: 16O if the charge share of real SPs called 8Be-alpha < 0.2 (the network's classes; a geometric
one-track/two-track test does not work: the two 8Be alphas go forward in a narrow cone, R ~ 0.97 vs 1.0).

  eval_estimators_A.py [gpu]   -> tables on: Geant4 130 test, toy E9.85 best/base/tails, E9.5 base, CNN sample
                                  (g190), data (truth-free checks + E_gamma arbiter on the 46 'GNN wrong' events)
"""
import sys, os, pickle, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gnn_model as gm, gnn_datasets as gd, error_analysis as EA, data_checks as DC
B = "/home/jovyan/TPCReco/claude_results/ml_gnn"
rob = lambda x: 0.7413 * np.subtract(*np.nanpercentile(x, [75, 25])) if np.isfinite(x).sum() > 2 else np.nan
VARIANTS = ("E0", "A1", "A1M", "A1MC")


def meanshift(y, w, h=2.0, n_seeds=25, iters=25):
    """modes of the weighted point cloud y (n, 3); returns list of (position, density) sorted by density."""
    if len(y) == 0 or w.sum() <= 0:
        return []
    keep = w > 1e-4 * w.max(); y, w = y[keep], w[keep]
    seeds = y[np.argsort(-w)[:n_seeds]].copy()
    for _ in range(iters):
        d2 = ((seeds[:, None, :] - y[None, :, :]) ** 2).sum(-1)
        k = w[None, :] * np.exp(-0.5 * d2 / h ** 2)
        seeds = (k @ y) / np.maximum(k.sum(1, keepdims=True), 1e-12)
    dens = (w[None, :] * np.exp(-0.5 * ((seeds[:, None, :] - y[None, :, :]) ** 2).sum(-1) / h ** 2)).sum(1)
    modes = []
    for j in np.argsort(-dens):                      # merge seeds that converged to the same mode
        if all(np.linalg.norm(seeds[j] - m) > h for m, _ in modes):
            modes.append((seeds[j], dens[j]))
    return modes


def estimate(R, variant, s_v=5.0, s_e=3.0, h=2.0, min_w=0.05):
    x, p, pc, off = R["xyz"].astype(float), R["p"].astype(float), R["pc"].astype(float), R["off"].astype(float)
    yv, ye = x + off[:, :3], x + off[:, 3:]
    wv, wa, wc = p ** 2, (p * pc[:, 0]) ** 2, (p * pc[:, 1]) ** 2
    if variant != "E0":
        lv = (1 + np.linalg.norm(off[:, :3], axis=1) / s_v) ** 2; le = (1 + np.linalg.norm(off[:, 3:], axis=1) / s_e) ** 2
        wv, wa, wc = wv / lv, wa / le, wc / le
    mean = lambda w, y: (w[:, None] * y).sum(0) / w.sum() if w.sum() >= min_w * (1 if variant == "E0" else 0.2) else np.full(3, np.nan)
    if variant in ("E0", "A1"):
        return mean(wv, yv), mean(wa, ye), mean(wc, ye)
    mv = meanshift(yv, wv, h); v = mv[0][0] if mv else np.full(3, np.nan)
    ma = meanshift(ye, wa, h); a = ma[0][0] if ma else np.full(3, np.nan)
    mc = meanshift(ye, wc, h); c = mc[0][0] if (mc and wc.sum() >= 0.2 * min_w) else np.full(3, np.nan)
    if variant == "A1MC" and not np.isfinite(c[0]):
        q = np.clip(R["sq"], 0, None).sum(1) * p; real = p > 0.5
        sh8 = (q * (pc.argmax(1) == 2))[real].sum() / max(q[real].sum(), 1e-9)
        if sh8 < 0.2:                                # not 8Be-like: look for a mis-labelled 12C among the alpha votes
            cand = [(m, d) for m, d in ma[1:] if np.linalg.norm(m - v) < 25 and np.linalg.norm(m - a) > 3 * h]
            if cand:
                c = cand[0][0]
    return v, a, c


def run_variants(model, G, P):
    Rw = EA.raw(model, G)
    for j, g in enumerate(G):
        if Rw[j] is not None:
            Rw[j]["sq"] = g["s_q"]
    out = {}
    for var in VARIANTS:
        E = np.full((len(G), 3, 3), np.nan)
        for j, R in enumerate(Rw):
            if R is None: continue
            E[j] = np.stack(estimate(R, var))
        out[var] = E
    return out


def mc_table(E, T, sel, label):
    rows = []
    tv, ta, tc = T["t_vtx"], T["t_aend"], T["t_cend"]
    Lt = np.linalg.norm(ta - tv, axis=1); Ct = np.linalg.norm(tc - tv, axis=1)
    for var in VARIANTS:
        v, a, c = E[var][:, 0], E[var][:, 1], E[var][:, 2]
        dL = (np.linalg.norm(a - v, axis=1) - Lt)[sel]; dC = (np.linalg.norm(c - v, axis=1) - Ct)[sel]
        rows.append(dict(sample=label, est=var, N=int(sel.sum()),
                         vtx_med=np.nanmedian(np.linalg.norm(v - tv, axis=1)[sel]), aend_med=np.nanmedian(np.linalg.norm(a - ta, axis=1)[sel]),
                         L_a_bias=np.nanmedian(dL), L_a_rob=rob(dL), L_a_tail3=np.nanmean(np.abs(dL) > 3),
                         cend_med=np.nanmedian(np.linalg.norm(c - tc, axis=1)[sel]), L_c_rob=rob(dC), c_missing=np.mean(~np.isfinite(c[sel, 0]))))
    return rows


def main(gpu="0"):
    dev = f"cuda:{gpu}"
    rows = []
    # --- 130 mbar MC with truth
    m130, _ = gm.load_model("v1_geant", "best", dev)
    for ds, lab in (("geant130_test", "Geant4 130 test (in-distribution)"),):
        G, meta = gd.load_graphs(ds); P = gm.predict(m130, G); T = gd.truth_and_reco(meta, P)
        E = run_variants(m130, G, P); sel = (T["rt"] == 1) & T["cont"] & ~P["skip"]
        rows += mc_table(E, T, sel, lab)
    for tag in ("E9.85_c0_best", "E9.85_c0_base", "E9.85_c0_tails", "E9.5_c0_base"):
        meta = dict(name=tag, graphs=[f"infer/{tag}.pkl"], geom="130", truth=None, tpcreco=None)
        G, meta = gd.load_graphs(meta); P = gm.predict(m130, G)
        E = run_variants(m130, G, P)
        Et, var = tag.split("_c0_"); t = np.load(f"/home/jovyan/TPCReco/claude_results/mcdata/mc/{Et}_c0_truth.npz")
        i = np.array([int(s[2]) for s in P["src"]])
        T = dict(t_vtx=t["vtx"][i], t_aend=t["a_stop"][i], t_cend=t["c_stop"][i])
        cont = gd._inside(T["t_vtx"], "130") & gd._inside(T["t_aend"], "130") & gd._inside(T["t_cend"], "130")
        sel = (t["rt"][i] == 1) & cont & ~P["skip"]
        rows += mc_table(E, T, sel, f"toy {tag} (electronics robustness; toy alpha end ~3 mm too long)")
    # --- 190 mbar CNN sample
    m190, _ = gm.load_model("g190", "best", dev)
    G, meta = gd.load_graphs("cnnref190"); P = gm.predict(m190, G); T = gd.truth_and_reco(meta, P)
    E = run_variants(m190, G, P)
    Lt = np.linalg.norm(T["t_aend"] - T["t_vtx"], axis=1); sel = (Lt > 30) & (Lt < 100) & ~P["skip"]
    rows += mc_table(E, T, sel, "CNN sample 190 mbar, alpha 30-100 mm (g190)")
    Tr = dict(T); E["TPCReco"] = np.stack([T["r_vtx"], T["r_aend"], T["r_cend"]], 1)
    zoff = np.nanmedian((T["r_vtx"][:, 2] - T["t_vtx"][:, 2])[sel]); E["TPCReco"][:, :, 2] -= zoff
    selr = sel & np.isfinite(T["r_vtx"][:, 0])
    global VARIANTS
    V0 = VARIANTS; VARIANTS = ("TPCReco",); rows += mc_table(E, T, selr, "CNN sample 190 mbar, alpha 30-100 mm (g190)"); VARIANTS = V0
    df = pd.DataFrame(rows).set_index(["sample", "est"])
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 100)
    print(df.round(3).to_string())
    # --- data
    G, meta = gd.load_graphs("data130"); P = gm.predict(m130, G); T = gd.truth_and_reco(meta, P)
    E = run_variants(m130, G, P)
    D = np.load(f"{B}/error_analysis/data_disagree.npz"); tag, gw = D["tag"], D["gw"]
    Lr = np.linalg.norm(T["r_aend"] - T["r_vtx"], axis=1)
    mr = DC.metrics(T["r_vtx"], T["r_aend"], T["r_cend"])
    drows = [dict(est="TPCReco", **{k: v for k, v in DC.summary("TPCReco", mr, tag).items() if k != "algo"})]
    for var in VARIANTS:
        e = E[var]; mg = DC.metrics(e[:, 0], e[:, 1], e[:, 2])
        okc = tag & np.isfinite(e[:, 2, 0])
        s = DC.summary(var, mg, tag & np.isfinite(mg["eg"]))
        Lg = np.linalg.norm(e[:, 1] - e[:, 0], axis=1); off = np.nanmedian((Lg - Lr)[tag])
        dis = tag & (np.abs(Lg - Lr - off) > 5)
        eg0 = np.nanmedian(mg["eg"][tag]); sg = rob(mg["eg"][tag])
        s.update(disagree=dis.sum() / tag.sum(), gw_fixed=np.mean(np.abs(Lg - Lr - off)[gw] < 5),
                 gw_on_peak=np.mean(np.abs(mg["eg"][gw] - eg0) < 2 * sg), c_missing=np.mean(~np.isfinite(e[tag, 2, 0])))
        s.pop("algo"); drows.append(dict(est=var, **s))
    print(f"\n== DATA: {tag.sum()} 16O-tagged events (TPCReco range >= 49 mm, GNN E0 8Be share < 0.2), same events for every row;")
    print(f"   gw_* = the {gw.sum()} events where the E_gamma arbiter found the E0 GNN wrong")
    print(pd.DataFrame(drows).set_index("est").round(3).to_string())
    pickle.dump(dict(mc=df, data=pd.DataFrame(drows)), open(f"{B}/error_analysis/estimators_A.pkl", "wb"))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "0")
