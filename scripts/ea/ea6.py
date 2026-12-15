import sys, pickle, numpy as np, pandas as pd
sys.path.insert(0,"scripts"); import event_display as ED
P=pickle.load(open("error_analysis/pred_data.pkl","rb")); D=np.load("error_analysis/data_disagree.npz"); O=pickle.load(open("error_analysis/estimators_all.pkl","rb"))
E=O[("v1_geant","data130")]["E"]["s3"]; T=O[("v1_geant","data130")]["T"]
ev=P["h_ev"]; pr=P["h_prob"].astype(float); pc=pr.argmax(1); q=np.clip(P["h_q"].astype(float),0,None); N=len(P["skip"])
fr=np.stack([np.bincount(ev,weights=q*(pc==k),minlength=N) for k in range(4)],1); fr/=fr.sum(1,keepdims=True)
rows={}
for lab,m in (("agree",D["tag"]&~D["dis"]),("GNN wrong",D["gw"])):
    rows[lab]={**{f"q_pred_{c}":np.mean(fr[m,k]) for k,c in enumerate(["noise","alpha","12C","8Be"])}, "sp_cls_8Be":np.mean(P["sp_cls_frac"][m,2])}
print(pd.DataFrame(rows).round(4).to_string())
# where is the GNN alpha end relative to the TPCReco alpha track? charge beyond the GNN end along the TPCReco direction
PV=np.array([[0.0,1.0],[0.866025404,-0.5],[-0.866025404,-0.5]])
rng=np.random.default_rng(3); rows_=rng.choice(np.where(D["gw"])[0],6,replace=False)
pts=[{"GNN": ("x","m",[E[r,0],E[r,1],E[r,2]]), "TPCReco": ("o","tab:orange",[T["r_vtx"][r],T["r_aend"][r],T["r_cend"][r]])} for r in rows_]
ED.show(P, list(rows_), pts, "error_analysis/data_gnn_wrong.png", "data: GNN α too short (Eγ arbiter)")
rows2=rng.choice(np.where(D["tag"]&~D["dis"])[0],3,replace=False)
pts=[{"GNN": ("x","m",[E[r,0],E[r,1],E[r,2]]), "TPCReco": ("o","tab:orange",[T["r_vtx"][r],T["r_aend"][r],T["r_cend"][r]])} for r in rows2]
ED.show(P, list(rows2), pts, "error_analysis/data_agree.png", "data: GNN and TPCReco agree")
print(rows_)
