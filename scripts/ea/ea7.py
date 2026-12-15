import pickle, numpy as np, pandas as pd
pd.set_option("display.width",250)
D=np.load("error_analysis/data_disagree.npz")
def feats(name):
    P=pickle.load(open(f"error_analysis/pred_{name}.pkl","rb")); N=len(P["skip"]); ev=P["h_ev"]
    pc=P["h_prob"].astype(float).argmax(1); q=np.clip(P["h_q"].astype(float),0,None)
    fr=np.stack([np.bincount(ev,weights=q*(pc==k),minlength=N) for k in range(4)],1); fr/=np.maximum(fr.sum(1,keepdims=True),1e-9)
    # strips per plane
    nstrip=np.zeros((N,3))
    key=(ev*3+P["h_plane"])*100000+np.round(P["h_u"]*10).astype(int)
    uk=np.unique(key); e_=uk//100000//3; p_=(uk//100000)%3
    np.add.at(nstrip,(e_,p_),1)
    # out-of-track charge: hits more than 10 mm in z outside the z-span of the GNN endpoints
    ends=np.stack([P["vtx"],P["aend"],P["cend"]],1)[:,:,2]
    zlo=np.nanmin(ends,1)[ev]; zhi=np.nanmax(ends,1)[ev]; out=(P["h_z"]<zlo-10)|(P["h_z"]>zhi+10)
    fout=np.bincount(ev,weights=q*out,minlength=N)/np.maximum(np.bincount(ev,weights=q,minlength=N),1e-9)
    return P, dict(noC=(fr[:,2]<0.02), be8=fr[:,3], narrow=nstrip.min(1)<=5, outq=fout)
res={}
for name in ("geant_test","toy_E9.78","data"):
    P,F=feats(name); T=P["T"]; ok=~P["skip"]
    if name=="data":
        sets={"data agree":D["tag"]&~D["dis"], "data GNN wrong":D["gw"], "data all tagged":D["tag"]}
    else:
        o16=ok&(T["rt"]==1)&T["cont"]&(P["variant"]==0 if name=="geant_test" else True)
        sets={f"{name} 16O":o16}
    for lab,m in sets.items():
        res[lab]=dict(N=m.sum(), no_12C_class=np.mean(F["noC"][m]), be8_charge=np.mean(F["be8"][m]), plane_le5_strips=np.mean(F["narrow"][m]),
                      outoftrack_charge_mean=np.mean(F["outq"][m]), frac_outq_gt5pct=np.mean(F["outq"][m]>0.05))
print(pd.DataFrame(res).T.round(4).to_string())
