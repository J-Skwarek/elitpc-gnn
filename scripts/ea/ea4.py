import sys, pickle, numpy as np, pandas as pd
sys.path.insert(0,"scripts"); import data_checks as DC
pd.set_option("display.width",250)
rob=lambda x: 0.7413*np.subtract(*np.nanpercentile(x,[75,25]))
O=pickle.load(open("error_analysis/estimators_all.pkl","rb"))
def mc_table(key, Lcut=None, with_reco=False):
    d=O[key]; T=d["T"]; s=(T["rt"]==1)&T["cont"]&d["ok"]
    tv,ta,tc=T["t_vtx"],T["t_aend"],T["t_cend"]; La=np.linalg.norm(ta-tv,axis=1)
    if Lcut: s&=(La>Lcut[0])&(La<Lcut[1])
    u=(ta-tv)/La[:,None]; rows={}
    algos=list(d["E"].items())
    if with_reco: algos.append(("TPCReco", np.stack([T["r_vtx"],T["r_aend"],T["r_cend"]],1)))
    for n,E in algos:
        m=s&np.isfinite(E[:,0,0]); v,a,c=E[:,0],E[:,1],E[:,2]
        if n=="TPCReco" and key[1]=="cnnref190":     # remove TPCReco's constant z offset (AGET delay) for a fair comparison
            v=v.copy();a=a.copy();c=c.copy(); off=np.nanmedian((v[:,2]-tv[:,2])[m]); v[:,2]-=off;a[:,2]-=off;c[:,2]-=off
        da=a-ta; lon=(da*u).sum(1); tr=np.linalg.norm(da-lon[:,None]*u,axis=1); dl=np.linalg.norm(a-v,axis=1)-La
        dlc=np.linalg.norm(c-v,axis=1)-np.linalg.norm(tc-tv,axis=1)
        rows[n]=dict(N=m.sum(), vtx_med=np.median(np.linalg.norm(v-tv,axis=1)[m]), aend_med=np.median(np.linalg.norm(da,axis=1)[m]), lon_rob=rob(lon[m]),
                     trans_med=np.median(tr[m]), L_bias=np.median(dl[m]), L_rob=rob(dl[m]), L_tail3=np.mean(np.abs(dl[m])>3),
                     cend_med=np.median(np.linalg.norm(c-tc,axis=1)[m]), Lc_rob=rob(dlc[m]))
    return pd.DataFrame(rows).T
for key,kw in ((("v1_geant","geant130_test"),{}),(("g190","geant190_test"),{}),(("g190","cnnref190"),dict(Lcut=(30,100),with_reco=True)),(("v1_geant","toy130_E9.78"),dict(with_reco=True))):
    print("==",key,kw); print(mc_table(key,**kw).round(3).to_string())
# data: truth-free checks per estimator
d=O[("v1_geant","data130")]; T=d["T"]; ok=d["ok"]&T["keep"]
okr=np.isfinite(T["r_vtx"][:,0])
Lr=np.linalg.norm(T["r_aend"]-T["r_vtx"],axis=1)
tag=ok&okr&(Lr>=49)&(d["P"]["sp_cls_frac"][:,2]<0.2)
rows=[DC.summary("TPCReco",DC.metrics(T["r_vtx"],T["r_aend"],T["r_cend"]),tag)]
for n,E in d["E"].items():
    r=DC.summary("GNN "+n,DC.metrics(E[:,0],E[:,1],E[:,2]),tag)
    dl=np.linalg.norm(E[:,1]-E[:,0],axis=1)-Lr; r["dis5"]=np.mean(np.abs(dl[tag]-np.median(dl[tag]))>5); rows.append(r)
print("== data, 16O tagged by both:",tag.sum()); print(pd.DataFrame(rows).set_index("algo").round(3).to_string())
