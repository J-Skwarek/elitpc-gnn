import numpy as np
B="/home/jovyan/TPCReco/claude_results/ml_gnn/graph"
M=dict(np.load(f"{B}/gs_mc.npz")); D=dict(np.load(f"{B}/gs_data.npz"))
L=[]; p=L.append
flat=M["a_cosz"]<0.2; steep=M["a_cosz"]>0.5
p("PLANAR GRAPHS (MC, mean over U,V,W and events; flat = |cos|<0.2)")
p("f  method   nodes/plane  edges/node  edge-purity  frag(all)  frag(flat)  hops-alpha(med)  build ms")
for f in (1,2,5):
    for m in ("grid","knn8","knn16","knn8s","knn16s","rad","del"):
        g=lambda k: np.nanmean([M[f"f{f}_{m}_{d}_{k}"] for d in "UVW"],0)
        n,e=g("n"),g("e")
        p(f"{f}  {m:7s} {np.mean(n):8.0f}   {np.mean(e/np.maximum(n,1)):7.1f}     {np.nanmean(g('epur')):.4f}     {np.nanmean(g('frag')):.4f}    {np.nanmean(g('frag')[flat]):.4f}     {np.nanmedian(g('hops_a')):6.0f}        {1e3*np.mean(g('t')):6.1f}")
p("")
p("SPACEPOINTS vs time rebinning f (MC): median / p99 / max candidates, NNLS-kept median, purity all/kept, coverage; max SPs in one time bin")
for f in (1,2,5):
    s=lambda k: M[f"f{f}_sp_{k}"]
    p(f"f={f}: cand {np.median(s('nsp')):.0f} / {np.percentile(s('nsp'),99):.0f} / {s('nsp').max():.0f}  kept {np.median(s('nkeep')):.0f}  "
      f"pur {np.nanmean(s('pur')):.3f}/{np.nanmean(s('pur_keep')):.3f} (flat {np.nanmean(s('pur')[flat]):.3f}/{np.nanmean(s('pur_keep')[flat]):.3f}, steep {np.nanmean(s('pur')[steep]):.3f})  "
      f"cov {np.nanmean(s('cov')):.4f} (flat {np.nanmean(s('cov')[flat]):.4f})  max/bin {np.median(s('max_per_bin')):.0f}/{s('max_per_bin').max():.0f}")
p("(note: MC sample is stratified in |cos|, flat events over-represented vs nature: 1/3 of events have |cos|<0.2 here vs ~20%)")
p("")
p("DATA (20 largest-SP events + 180 random): candidates median / p90 / max, hit nodes (sum UVW) median / max")
for f in (1,2,5):
    s=D[f"f{f}_sp_nsp"]; nh=sum(D[f"f{f}_grid_{d}_n"] for d in "UVW")
    p(f"f={f}: SP {np.median(s):.0f} / {np.percentile(s,90):.0f} / {s.max():.0f}   kept {np.median(D[f'f{f}_sp_nkeep']):.0f} / max {D[f'f{f}_sp_nkeep'].max():.0f}   hits {np.median(nh):.0f} / {nh.max():.0f}")
big=np.argsort(-D["nsp_pix"])[:20]
p(f"20 largest data events: |cos th_z| median {np.median(D['a_cosz'][big]):.2f}, pixel-SPs {D['nsp_pix'][big].min():.0f}-{D['nsp_pix'][big].max():.0f}; f=5 SPs {np.median(D['f5_sp_nsp'][big]):.0f} (max {D['f5_sp_nsp'][big].max():.0f}), kept {np.median(D['f5_sp_nkeep'][big]):.0f}")
open(f"{B}/graph_summary.txt","w").write("\n".join(L)+"\n"); print("\n".join(L))
