import pickle, numpy as np, pandas as pd
pd.set_option("display.width",250)
PV=np.array([[0.0,1.0],[0.866025404,-0.5],[-0.866025404,-0.5]])
rows={}; EV={}
for name in ("geant_test","toy_E9.78","data"):
    P=pickle.load(open(f"error_analysis/pred_{name}.pkl","rb")); T=P["T"]
    ok=~P["skip"]&np.isfinite(P["vtx"][:,0])
    if name=="data": ok&=T["keep"]
    if name=="geant_test": ok&=P["variant"]==0
    tag=ok&(P["sp_cls_frac"][:,2]<0.2)                   # GNN 16O tag (same for all samples)
    ev=P["h_ev"]; pr=P["h_prob"].astype(float); pc=pr.argmax(1); conf=pr.max(1); q=np.clip(P["h_q"].astype(float),0,None)
    N=len(ok)
    def per_ev(x,w=None):
        w=np.ones(len(x)) if w is None else w
        return np.bincount(ev,weights=x*w,minlength=N)/np.maximum(np.bincount(ev,weights=w,minlength=N),1e-9)
    noise_q=per_ev((pc==0).astype(float),q); conf_q=per_ev(conf,q); lowconf=per_ev((conf<0.8).astype(float),q)
    # 12C-predicted charge far (>25 mm) from the predicted vertex, in each plane projection
    vv=P["vtx"][ev]; uv=(PV[P["h_plane"]]*vv[:,:2]).sum(1); d2=np.hypot(P["h_u"]-uv, P["h_z"]-vv[:,2])
    cfar=np.bincount(ev,weights=q*((pc==2)&(d2>25)),minlength=N)/np.maximum(np.bincount(ev,weights=q*(pc==2),minlength=N),1e-9)
    # alpha predicted charge near the vertex (<3 mm) vs 12C there: confusion at the vertex
    qp=P["g_qplane"]
    L=np.linalg.norm(P["aend"]-P["vtx"],axis=1); Lc=np.linalg.norm(P["cend"]-P["vtx"],axis=1)
    f=lambda x,m: np.nanmedian(x[m])
    rows[name]=dict(events=int(ok.sum()), tagged16O=f"{tag.sum()} ({tag.sum()/ok.sum():.0%})",
        n_hit=f(P["g_nhit"],ok), n_sp=f(P["n_sp"],ok), sp_per_hit=f(P["n_sp"]/np.maximum(P["g_nhit"],1),ok),
        hit_q_median=f(P["g_qhit_med"],ok), npix_mean=f(P["g_npix_mean"],ok), V_over_U=f(qp[:,1]/qp[:,0],ok), W_over_U=f(qp[:,2]/qp[:,0],ok),
        pred_noise_charge=f(noise_q,ok), hit_conf_mean=f(conf_q,ok), lowconf_charge_frac_p90=np.nanpercentile(lowconf[ok],90),
        C_charge_far_from_vtx_mean=np.nanmean(cfar[tag]), frac_ev_Cfar_gt10pct=np.mean(cfar[tag]>0.1),
        alpha_L_median=f(L,tag), C_L_median=f(Lc,tag))
    EV[name]=dict(ok=ok,tag=tag,lowconf=lowconf,cfar=cfar,conf=conf_q,L=L,Lc=Lc,P=P)
print(pd.DataFrame(rows).to_string())
pickle.dump({k:{kk:vv for kk,vv in v.items() if kk!="P"} for k,v in EV.items()}, open("error_analysis/shift_ev.pkl","wb"))
