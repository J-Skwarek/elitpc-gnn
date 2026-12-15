import pickle, numpy as np, pandas as pd
pd.set_option("display.width",220)
P=pickle.load(open("error_analysis/pred_geant_test.pkl","rb")); T=P["T"]
rob=lambda x: 0.7413*np.subtract(*np.nanpercentile(x,[75,25]))
ok=~P["skip"]&np.isfinite(P["vtx"][:,0])
o16=(T["rt"]==1)&T["cont"]
print("events",len(ok),"skipped",(~ok).sum(),"| rt counts",dict(zip(*np.unique(T["rt"],return_counts=True))),"| contained 16O",o16.sum())
s=o16&ok
tv,ta,tc=T["t_vtx"],T["t_aend"],T["t_cend"]; v,a,c=P["vtx"],P["aend"],P["cend"]
La=np.linalg.norm(ta-tv,axis=1); u=(ta-tv)/La[:,None]
dv=np.linalg.norm(v-tv,axis=1); da=a-ta; dan=np.linalg.norm(da,axis=1); lon=(da*u).sum(1); tr=np.linalg.norm(da-lon[:,None]*u,axis=1)
dl=np.linalg.norm(a-v,axis=1)-La; dc=np.linalg.norm(c-tc,axis=1); Lc=np.linalg.norm(tc-tv,axis=1); dlc=np.linalg.norm(c-v,axis=1)-Lc
cz=np.abs(u[:,2]); cb=u[:,0]
def row(m):
    if m.sum() < 10: return dict(N=int(m.sum()))
    return dict(N=int(m.sum()), vtx_med=np.median(dv[m]), vtx_68=np.percentile(dv[m],68), aend_med=np.median(dan[m]), a_long_rob=rob(lon[m]), a_trans_med=np.median(tr[m]),
                L_bias=np.median(dl[m]), L_rob=rob(dl[m]), cend_med=np.median(dc[m]), Lc_bias=np.median(dlc[m]), Lc_rob=rob(dlc[m]),
                f_vtx3=np.mean(dv[m]>3), f_aend5=np.mean(dan[m]>5), f_L5=np.mean(np.abs(dl[m])>5))
R={"all 16O": row(s)}
for vv in range(4): R[f"noise variant {vv}"]=row(s&(P["variant"]==vv))
for lo,hi in ((0,.2),(.2,.5),(.5,.8),(.8,1.01)): R[f"|cos θz| {lo}-{hi}"]=row(s&(cz>=lo)&(cz<hi))
for lo,hi in ((0,15),(15,30),(30,45),(45,70),(70,200)): R[f"α L {lo}-{hi} mm"]=row(s&(La>=lo)&(La<hi))
for lo,hi in ((0,3),(3,6),(6,20)): R[f"12C L {lo}-{hi} mm"]=row(s&(Lc>=lo)&(Lc<hi))
for lo,hi in ((-1,-.5),(-.5,.5),(.5,1.01)): R[f"cos θbeam {lo}-{hi}"]=row(s&(cb>=lo)&(cb<hi))
D=pd.DataFrame(R).T; print(D.round(3).to_string())
np.savez("error_analysis/geant_test_errors.npz", s=s, dv=dv, dan=dan, lon=lon, tr=tr, dl=dl, dc=dc, cz=cz, La=La, Lc=Lc, cb=cb)
