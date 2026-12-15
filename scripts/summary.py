"""Text summary of sp/*.npz (MC vs data) -> stdout and sp/summary.txt"""
import numpy as np, glob, sys
B = "/home/jovyan/TPCReco/claude_results/ml_gnn"; sub = sys.argv[1] if len(sys.argv) > 1 else "sp"
def load(p):
    fs = [np.load(f) for f in sorted(glob.glob(p))]
    return {k: np.concatenate([f[k] for f in fs]) for k in fs[0].files}
M, D = load(f"{B}/{sub}/mc_*.npz"), load(f"{B}/{sub}/data_*.npz")
L = []
p = L.append
q = lambda v: "%.3f [%.3f-%.3f]" % (np.nanmedian(v), *np.nanpercentile(v, [16, 84]))
p(f"events: MC {len(M['ev_i'])} (16O {np.sum(M['ev_rt']==1)}, 8Be {np.sum(M['ev_rt']==6)}), data {len(D['ev_i'])}")
for k in ["nsp", "nkeep", "ncell", "pur_line", "pur_line_keep", "a_len"]:
    p(f"{k:14s} median [16-84%]  MC {q(M['ev_'+k])}   data {q(D['ev_'+k])}")
for k in ["nhit", "qused", "qused_keep"]:
    p(f"{k:14s} U,V,W median  MC {np.round(np.median(M['ev_'+k],0),3)}  data {np.round(np.median(D['ev_'+k],0),3)}")
for k in ["pur_true", "pur_true_keep", "cov_a", "cov_rest", "covk_a", "covk_rest", "ghost_same", "ghost_noise", "real_line"]:
    p(f"{k:14s} MC mean {np.nanmean(M['ev_'+k]):.3f}  median {np.nanmedian(M['ev_'+k]):.3f}")
w = lambda X, a, n: np.nansum(X["ev_" + a] * X["ev_" + n]) / X["ev_" + n][np.isfinite(X["ev_" + a])].sum()
p(f"SP-weighted purity: MC truth all {w(M,'pur_true','nsp'):.3f} kept {w(M,'pur_true_keep','nkeep'):.3f} | "
  f"line proxy MC {w(M,'pur_line','nsp'):.3f}/{w(M,'pur_line_keep','nkeep'):.3f}  data {w(D,'pur_line','nsp'):.3f}/{w(D,'pur_line_keep','nkeep'):.3f}")
bins = [0, 0.1, 0.2, 0.3, 0.5, 0.7, 1.01]
p("|cos th_z|  nMC  MCtruth all/kept   MCline all/kept | ndata  data line all/kept | median nSP MC/data")
for lo, hi in zip(bins[:-1], bins[1:]):
    m = (M["ev_a_cosz"] >= lo) & (M["ev_a_cosz"] < hi); d = (D["ev_a_cosz"] >= lo) & (D["ev_a_cosz"] < hi)
    p(f"{lo:.1f}-{hi:.1f}  {m.sum():4d}   {np.nanmean(M['ev_pur_true'][m]):.3f}/{np.nanmean(M['ev_pur_true_keep'][m]):.3f}"
      f"   {np.nanmean(M['ev_pur_line'][m]):.3f}/{np.nanmean(M['ev_pur_line_keep'][m]):.3f} | {d.sum():4d}  "
      f"{np.nanmean(D['ev_pur_line'][d]):.3f}/{np.nanmean(D['ev_pur_line_keep'][d]):.3f} | {np.median(M['ev_nsp'][m]):.0f}/{np.median(D['ev_nsp'][d]):.0f}")
for nm, X in (("MC", M), ("data", D)):
    for lo, hi, t in ((0.5, 1.01, "steep"), (0, 0.2, "flat")):
        s = (X["sp_a_cosz"] >= lo) & (X["sp_a_cosz"] < hi)
        p(f"{nm:4s} {t:5s} SP distance to line, 50/68/90/95%: {np.round(np.percentile(X['sp_dline'][s],[50,68,90,95]),2)}")
open(f"{B}/{sub}/summary.txt", "w").write("\n".join(L) + "\n"); print("\n".join(L))
