"""GNN vs TPCReco (and the CNN, when its predictions exist) on the CNN reference sample
resources/TPCReco_MC_final_sample.root (190 mbar gun MC, 889 events; extracted to cnnref/ by extract_final_sample.py).

  compare_190.py <gnn_run> [cnn_pred.npz]

GNN predictions: infer/cnnref_<run>.npz (infer_gnn.py on infer/cnnref_final.pkl, built with ELITPC_GEOM=190).
Optional CNN predictions: npz with 'pred' (N, 3, 3) = [vertex, alpha end, carbon end] in mm (XYZ), in the event order
of the ROOT file (as the WAWTPC_ML notebooks produce them).
Residuals RECO - GEN; sigma_rob = 0.7413 IQR. 'CNN range' = alpha length 30-100 mm, the selection of the CNN
training/test set (MergedEvent_..._filtered_length_30-100mm). UVWT uses utility_functions.XYZtoUVWT_single
(190 mbar, 6.46 mm/us): strip units for u/v/w, time cells for t, the units of WAWTPC_ML_UVWT.ipynb.
"""
import sys, numpy as np, pandas as pd
B = "/home/jovyan/TPCReco/claude_results/ml_gnn"
rob = lambda x: 0.7413 * np.subtract(*np.nanpercentile(x, [75, 25]))


def uvwt(p):
    ref = np.array([-138.9971, 98.25]); phi = np.pi / 6; f = 1 / 25.0 * 6.46
    u = -(p[:, 1] - 99.75)
    v = (p[:, 0] - ref[0]) * np.cos(phi) - (p[:, 1] - ref[1]) * np.sin(phi)
    w = (p[:, 0] - ref[0]) * np.cos(-phi) - (p[:, 1] - ref[1]) * np.sin(-phi) + 98.75
    return np.stack([u / 1.5, v / 1.5, w / 1.5, p[:, 2] / f + 256 + 5], 1)


def load(run, cnn=None):
    T = np.load(f"{B}/cnnref/final_truth.npz")
    N = len(T["eventId"])
    ia = np.argmax(T["sim_pid"] == 1, 1); ic = np.argmax(T["sim_pid"] == 2, 1); r = np.arange(N)
    S = {"t": np.stack([T["sim_start"][r, ia], T["sim_end"][r, ia], T["sim_end"][r, ic]], 1)}
    ra = np.argmax(T["reco_pid"] == 1, 1); rc = np.argmax(T["reco_pid"] == 2, 1)
    okr = (T["reco_pid"] == 1).any(1) & (T["reco_pid"] == 2).any(1)
    S["r"] = np.where(okr[:, None, None], np.stack([T["reco_start"][r, ra], T["reco_end"][r, ra], T["reco_end"][r, rc]], 1), np.nan)
    d = np.load(f"{B}/infer/cnnref_{run}.npz"); i = d["src"][:, 2]
    S["g"] = np.full((N, 3, 3), np.nan)
    S["g"][i] = np.where(d["skip"][:, None, None], np.nan, np.stack([d["vtx"], d["aend"], d["cend"]], 1))
    if cnn:
        S["c"] = np.load(cnn)["pred"].reshape(N, 3, 3)
    return S


def table(S, sel):
    rows = []
    t = S["t"]; Lt = np.linalg.norm(t[:, 1] - t[:, 0], axis=1); Ct = np.linalg.norm(t[:, 2] - t[:, 0], axis=1)
    for name, a in (("GNN", "g"), ("TPCReco", "r"), ("CNN", "c")):
        if a not in S: continue
        p = S[a]; ok = sel & np.isfinite(p[:, 0, 0])
        if not ok.any(): continue
        row = {"algo": name, "N": int(ok.sum()), "eff": ok.sum() / sel.sum()}
        for k, part in enumerate(("Vtx", "Alpha", "Carbon")):
            dx = p[ok, k] - t[ok, k]
            for j, c in enumerate("xyz"):
                row[f"{c}{part} sig_rob"] = rob(dx[:, j])
            row[f"{part} |d| median"] = np.median(np.linalg.norm(dx, axis=1))
            du = uvwt(p[ok, k]) - uvwt(t[ok, k])
            for j, c in enumerate("uvwt"):
                row[f"{c}{part} mu"] = du[:, j].mean(); row[f"{c}{part} sig"] = du[:, j].std(); row[f"{c}{part} sig_rob"] = rob(du[:, j])
        La = np.linalg.norm(p[ok, 1] - p[ok, 0], axis=1) - Lt[ok]; Lc = np.linalg.norm(p[ok, 2] - p[ok, 0], axis=1) - Ct[ok]
        row.update({"LAlpha bias": np.median(La), "LAlpha sig_rob": rob(La), "LCarbon bias": np.median(Lc), "LCarbon sig_rob": rob(Lc),
                    "LAlpha |pull|/d<0.05": np.mean(np.abs(La) / Lt[ok] < 0.05)})
        rows.append(row)
    return pd.DataFrame(rows).set_index("algo").T


if __name__ == "__main__":
    S = load(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
    Lt = np.linalg.norm(S["t"][:, 1] - S["t"][:, 0], axis=1)
    pd.set_option("display.max_rows", 200); pd.set_option("display.width", 200)
    for lab, sel in (("all events", np.ones(len(Lt), bool)), ("CNN range: alpha length 30-100 mm", (Lt > 30) & (Lt < 100))):
        print(f"== {lab} ({sel.sum()})"); print(table(S, sel).round(3).to_string())
