"""Like infer_gnn.py, but with gnn_model.predict and the default event estimator A (local weighting + mode seeking +
12C fallback), so that the ELITPC_analysis_GNN_<run> notebooks use the same estimator as notebooks/*.ipynb.
Writes infer/<set>_<run>_A.npz with the keys of infer_gnn.py (+ bend: the two 8Be-alpha ends).

  infer_A.py RUN [CKPT] [--cpu]      (all comparison sets: mc_0..3, E9.85 best/base/tails, E9.5 base, data_0..9)
"""
import sys, os, pickle, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch, gnn_model as gm
B = "/home/jovyan/TPCReco/claude_results/ml_gnn"
run = sys.argv[1]; ckpt = sys.argv[2] if len(sys.argv) > 2 and not sys.argv[2].startswith("--") else "best"
dev = "cpu" if ("--cpu" in sys.argv or not torch.cuda.is_available()) else "cuda:0"
torch.set_num_threads(int(os.environ.get("THREADS", "2")))
model, args = gm.load_model(run, ckpt, dev)


def key(src):
    return (0 if src[0] == "mc" else 1 if src[0] == "data" else 2, int(src[1]), int(src[2])) if isinstance(src[0], str) \
        else (2, int(src[0]), int(src[1]))


def go(files, out, hits=False):
    G = []
    for f in files:
        G += pickle.load(open(f, "rb"))
    P = gm.predict(model, G, budget=args["edge_budget"], hits=hits, estimator="A")
    O = dict(src=np.array([key(s) for s in P["src"]]), skip=P["skip"], n_sp=P["n_sp"],
             n_hit=np.array([len(g["h_u"]) if "h_u" in g else 0 for g in G]),
             p_real_mean=P["p_real_mean"], q_noise_frac=P["q_noise_frac"], sp_cls_frac=P["sp_cls_frac"],
             rt=P["rt"], contained=P["contained"], bend=P["bend"])
    for k in ("vtx", "aend", "cend", "t_vtx", "t_aend", "t_cend"):
        O[k] = P[k]
    if hits:
        O.update({k: v for k, v in P.items() if k.startswith("h_")})
    np.savez(f"{B}/infer/{out}", **O)
    print(out, len(G), "events", flush=True)


I = f"{B}/infer"
go([f"{I}/mc_{c}.pkl" for c in range(4)], f"mc_{run}_A.npz")
go([f"{I}/mc_0.pkl"], f"mc_c0_{run}_A_hits.npz", hits=True)
for s in ("E9.85_c0_best", "E9.85_c0_base", "E9.85_c0_tails", "E9.5_c0_base"):
    go([f"{I}/{s}.pkl"], f"{s}_{run}_A.npz")
go([f"{I}/data_{k}.pkl" for k in range(10)], f"data_{run}_A.npz", hits=True)
os.link(f"{I}/data_{run}_A.npz", f"{I}/data_{run}_A_hits.npz") if not os.path.exists(f"{I}/data_{run}_A_hits.npz") else None
print("done", run)
