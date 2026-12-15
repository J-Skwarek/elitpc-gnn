import sys, pickle, numpy as np
sys.path.insert(0,"scripts"); import gnn_model as gm, error_analysis as EA, gnn_datasets as gd
rob=lambda x: 0.7413*np.subtract(*np.nanpercentile(x,[75,25]))
def est(R, scale):
    x,p,pc,off=R["xyz"],R["p"],R["pc"],R["off"]; yv,ye=x+off[:,:3],x+off[:,3:]
    k=lambda o: 1.0 if scale is None else 1/(1+np.linalg.norm(o,axis=1)/scale)**2
    return EA.wmean(p**2*k(off[:,:3]),yv),EA.wmean((p*pc[:,0])**2*k(off[:,3:]),ye)
model,_=gm.load_model("v1_geant","best","cuda:1")
print(f"{'sample':16s} {'N':>5s} | {'E0 vtx':>7s} {'E0 Lbias':>8s} {'E0 Lrob':>7s} | {'s3 vtx':>7s} {'s3 Lbias':>8s} {'s3 Lrob':>7s}")
for s in ("E9.78_c0_best","E9.85_c0_best","E9.85_c0_base","E9.85_c0_tails","E9.5_c0_base"):
    G=pickle.load(open(f"infer/{s.replace('E9.78_c0_best','mc_0')}.pkl","rb")); R=EA.raw(model,G)
    t=np.load(f"../mcdata/mc/{s.split('_')[0]}_c0_truth.npz")
    i=np.array([int(g["src"][2]) for g in G]); ok=np.array([r is not None for r in R])
    cont=gd._inside(t["vtx"][i],"130")&gd._inside(t["a_stop"][i],"130")&gd._inside(t["c_stop"][i],"130")
    m=ok&cont&(t["rt"][i]==1); out=[]
    for sc in (None,3):
        V=np.array([est(R[j],sc)[0] if m[j] else [np.nan]*3 for j in range(len(G))]); A=np.array([est(R[j],sc)[1] if m[j] else [np.nan]*3 for j in range(len(G))])
        tv,ta=t["vtx"][i],t["a_stop"][i]
        dv=np.linalg.norm(V-tv,axis=1)[m]; dl=(np.linalg.norm(A-V,axis=1)-np.linalg.norm(ta-tv,axis=1))[m]
        out+= [np.median(dv), np.median(dl), rob(dl)]
    print(f"{s:16s} {m.sum():5d} | {out[0]:7.2f} {out[1]:+8.2f} {out[2]:7.2f} | {out[3]:7.2f} {out[4]:+8.2f} {out[5]:7.2f}")
