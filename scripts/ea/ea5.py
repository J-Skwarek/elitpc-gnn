import sys, pickle, numpy as np, pandas as pd
sys.path.insert(0,"scripts"); import data_checks as DC
O=pickle.load(open("error_analysis/estimators_all.pkl","rb")); SH=pickle.load(open("error_analysis/shift_ev.pkl","rb"))
EST="s3"
def analyse(key, label):
    d=O[key]; T=d["T"]; E=d["E"][EST]
    ok=d["ok"]&T.get("keep",np.ones(len(d["ok"]),bool))&np.isfinite(T["r_vtx"][:,0])
    Lr=np.linalg.norm(T["r_aend"]-T["r_vtx"],axis=1); Lg=np.linalg.norm(E[:,1]-E[:,0],axis=1)
    tag=ok&(Lr>=49)&(d["P"]["sp_cls_frac"][:,2]<0.2)
    mg=DC.metrics(E[:,0],E[:,1],E[:,2]); mr=DC.metrics(T["r_vtx"],T["r_aend"],T["r_cend"])
    off=np.median((Lg-Lr)[tag]); dis=tag&(np.abs(Lg-Lr-off)>5)
    eg0=np.median(mg["eg"][tag]); er0=np.median(mr["eg"][tag]); sg=DC.rob(mg["eg"][tag]); sr=DC.rob(mr["eg"][tag])
    pg=np.abs(mg["eg"]-eg0)/sg; pr=np.abs(mr["eg"]-er0)/sr       # pull of each algorithm's E_gamma from its own peak
    gw=dis&(pg>3)&(pr<2); rw=dis&(pr>3)&(pg<2); both=dis&(pg>3)&(pr>3); neither=dis&(pg<=3)&(pr<=3)&~gw&~rw
    print(f"== {label}: tagged {tag.sum()}, disagree >5 mm: {dis.sum()} ({dis.sum()/tag.sum():.1%}); offset {off:+.2f} mm")
    print(f"   Eγ arbiter: GNN off-peak only {gw.sum()}, TPCReco off-peak only {rw.sum()}, both off {both.sum()}, both on-peak/unclear {dis.sum()-gw.sum()-rw.sum()-both.sum()}")
    if T["has_truth"]:
        Lt=np.linalg.norm(T["t_aend"]-T["t_vtx"],axis=1); trueL=(np.abs(Lg-Lt)>3), (np.abs(Lr-Lt-np.median((Lr-Lt)[tag]))>3)
        print(f"   truth check on these: GNN wrong {np.mean(trueL[0][dis]):.0%}, TPCReco wrong {np.mean(trueL[1][dis]):.0%}  | Eγ arbiter says GNN wrong in {np.mean(trueL[0][gw]) if gw.any() else np.nan:.0%} correctly")
    return dict(d=d,tag=tag,dis=dis,gw=gw,rw=rw,E=E,T=T,Lr=Lr,Lg=Lg)
mc=analyse(("v1_geant","toy130_E9.78"),"toy MC 9.78 MeV (v1_geant)")
da=analyse(("v1_geant","data130"),"DATA (v1_geant)")
# what characterises GNN-wrong data events
S=SH["data"]; E=da["E"]; T=da["T"]
u=(T["r_aend"]-T["r_vtx"]); u/=np.linalg.norm(u,axis=1)[:,None]; cz=np.abs(u[:,2])
P=pickle.load(open("error_analysis/pred_data.pkl","rb"))
rows={}
for lab,m in (("all tagged",da["tag"]),("agree",da["tag"]&~da["dis"]),("GNN wrong (Eγ)",da["gw"]),("TPCReco wrong (Eγ)",da["rw"])):
    rows[lab]=dict(N=m.sum(), cos_z_med=np.median(cz[m]), L_TPC_med=np.median(da["Lr"][m]), L_GNN_minus_TPC_med=np.median((da["Lg"]-da["Lr"])[m]),
                   n_hit=np.median(P["g_nhit"][m]), lowconf_q=np.mean(S["lowconf"][m]), Cfar=np.mean(S["cfar"][m]), frac_Cfar10=np.mean(S["cfar"][m]>0.1),
                   Lr_gt65=np.mean(da["Lr"][m]>65))
print(pd.DataFrame(rows).round(3).to_string())
np.savez("error_analysis/data_disagree.npz", tag=da["tag"], dis=da["dis"], gw=da["gw"], rw=da["rw"])
