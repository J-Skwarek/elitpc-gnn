import re, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
B="/home/jovyan/TPCReco/claude_results/ml_gnn"
D=dict(np.load(f"{B}/graph/gs_data.npz"))
plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False,"axes.grid":True,"grid.color":"#e6e6e6"})
fig,ax=plt.subplots(1,2,figsize=(11,3.8),constrained_layout=True)
cols={1:"#2a6fdb",2:"#7a7a7a",5:"#e0623a"}
for f in (1,2,5):
    for key,ls,lab in ((f"f{f}_sp_nsp","-","candidates"),(f"f{f}_sp_nkeep",":","after NNLS")):
        v=np.sort(D[key]); ax[0].plot(v,1-np.arange(len(v))/len(v),color=cols[f],ls=ls,lw=2,label=f"{f*0.2:.1f} mm bins, {lab}")
ax[0].set_xscale("log"); ax[0].set_yscale("log"); ax[0].set_xlabel("spacepoints per event"); ax[0].set_ylabel("fraction of events above")
ax[0].set_title("real data (200 events incl. the 20 largest)",fontsize=10); ax[0].legend(frameon=False,fontsize=7)
R=[dict(re.findall(r"(\w+)=([\d.]+)",l)) for l in open(f"{B}/graph/mem_bench.txt")]
for sel,c,lab in ((lambda r:r["H"]=="64" and r["ckpt"]=="0" and r["amp"]=="0","#2a6fdb","H=64, fp32"),
                  (lambda r:r["H"]=="128","#7a7a7a","H=128, fp32"),
                  (lambda r:r["ckpt"]=="1" or r["amp"]=="1","#e0623a","H=64, checkpointing or bf16")):
    rr=[r for r in R if sel(r)]
    ax[1].scatter([float(r["edges"])/1e3 for r in rr],[float(r["peakMB"])/1e3 for r in rr],color=c,s=30,label=lab)
x=np.linspace(0,1400,10); ax[1].plot(x,x*11.5e-3,color="#2a6fdb",lw=1,ls="--",label="11.5 kB per edge")
ax[1].axhline(22,color="k",lw=1,ls=":"); ax[1].text(20,22.5,"free on each L40S now (~22 GB)",fontsize=8)
ax[1].set_xlabel("edges in the batch [thousands]"); ax[1].set_ylabel("peak memory, fwd+bwd [GB]"); ax[1].legend(frameon=False,fontsize=8)
ax[1].set_title("NuGraph2-style model, 5 iterations (CPU measurement)",fontsize=10)
fig.savefig(f"{B}/fig/graph_size_memory.png",dpi=140)
