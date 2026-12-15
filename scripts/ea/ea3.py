import sys, pickle, numpy as np, pandas as pd
sys.path.insert(0,"scripts"); import gnn_model as gm, gnn_datasets as gd, error_analysis as EA, data_checks as DC
pd.set_option("display.width",250)
rob=lambda x: 0.7413*np.subtract(*np.nanpercentile(x,[75,25]))
def est(R, scale, power=2):
    x,p,pc,off=R["xyz"],R["p"],R["pc"],R["off"]; yv,ye=x+off[:,:3],x+off[:,3:]
    dv=np.linalg.norm(off[:,:3],axis=1); de=np.linalg.norm(off[:,3:],axis=1)
    k=lambda d: 1.0 if scale is None else 1/(1+d/scale)**power
    wv=p**2*k(dv); wa=(p*pc[:,0])**2*k(de); wc=(p*pc[:,1])**2*k(de)
    return EA.wmean(wv,yv),EA.wmean(wa,ye),EA.wmean(wc,ye)
CFG=[("E0",None,2),("s10",10,2),("s5",5,2),("s3",3,2),("s2",2,2),("s1",1,2),("s3p4",3,4)]
out={}
for run,ds,dev in (("v1_geant","geant130_test","cuda:1"),("g190","geant190_test","cuda:1"),("v1_geant","toy130_E9.78","cuda:1"),("v1_geant","data130","cuda:1"),("g190","cnnref190","cuda:1")):
    model,_=gm.load_model(run,"best",dev); G,meta=gd.load_graphs(ds); P=gm.predict(model,G); R=EA.raw(model,G); T=gd.truth_and_reco(meta,P)
    ok=np.array([r is not None for r in R])
    E={n:np.full((len(G),3,3),np.nan) for n,_,_ in CFG}
    for j in np.where(ok)[0]:
        for n,s,pw in CFG: E[n][j]=np.array(est(R[j],s,pw))
    out[(run,ds)]=dict(E=E,T=T,ok=ok,P={k:P[k] for k in ("sp_cls_frac","src","skip")})
    print("done",run,ds,flush=True)
pickle.dump(out,open("error_analysis/estimators_all.pkl","wb"),protocol=4)
