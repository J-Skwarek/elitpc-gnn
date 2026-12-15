"""Run a trained GNN on graph pickles and write per-event (and optionally per-hit) predictions.

  infer_gnn.py --run v0_mirror --ckpt last --gpu 0 --out X.npz [--split test] [--hits 1] g1.pkl g2.pkl ...

Per event (absolute coordinates, same frame as the graphs = truth frame of the MC):
  src (3: file key, chunk/file, event index), skip, n_sp, n_hit, vtx, aend, cend (3 each),
  p_real_mean, q_noise_frac (hit charge predicted noise), sp_cls_frac (3: charge share of real SPs predicted
  alpha / 12C / 8Be-alpha), truth if present: t_vtx, t_aend, t_cend, rt, contained
--split test keeps only events of the training split 'test' (for labelled MC graphs).
--hits 1 also stores per-hit: ev, plane, u, z, q, npix, true class, predicted class probabilities.
"""
import sys, os, pickle, argparse, numpy as np
ap = argparse.ArgumentParser()
ap.add_argument("--run", default="v0_mirror"); ap.add_argument("--ckpt", default="last"); ap.add_argument("--gpu", default="0")
ap.add_argument("--out", required=True); ap.add_argument("--split", default=""); ap.add_argument("--hits", type=int, default=0)
ap.add_argument("files", nargs="+")
A = ap.parse_args()
sys.argv = ["train_gnn.py", "--name", A.run, "--gpu", A.gpu]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import json, torch
import train_gnn as tg
args = json.load(open(f"{tg.OUT}/args.json"))
model = tg.Net(args["hidden"], args["iters"]).to(tg.dev)
model.load_state_dict(torch.load(f"{tg.OUT}/{A.ckpt}.pt", map_location=tg.dev)); model.eval()

G = []
for f in A.files:
    for g in pickle.load(open(f, "rb")):
        src = g["src"]
        if A.split and tg.split_of(src[0], src[1]) != A.split:
            continue
        if "s_xyz" in g and len(g["trk_stop"]) == 0:      # unlabelled graph built with an empty dummy truth
            g["trk_stop"] = np.zeros((1, 3), np.float32); g["trk_pid"] = np.zeros(1, np.int8)
        G.append(g)
print("events", len(G), flush=True)


def key(src):
    return (0 if src[0] == "mc" else 1 if src[0] == "data" else 2, int(src[1]), int(src[2])) if isinstance(src[0], str) \
        else (2, int(src[0]), int(src[1]))


N = len(G)
O = dict(src=np.array([key(g["src"]) for g in G]), skip=np.array([bool(g.get("skip", False)) for g in G]),
         n_sp=np.array([len(g["s_xyz"]) if "s_xyz" in g else g.get("n_sp", 0) for g in G]),
         n_hit=np.array([len(g["h_u"]) if "h_u" in g else 0 for g in G]))
for k in ("vtx", "aend", "cend", "t_vtx", "t_aend", "t_cend"):
    O[k] = np.full((N, 3), np.nan, np.float32)
O["p_real_mean"] = np.full(N, np.nan); O["q_noise_frac"] = np.full(N, np.nan); O["sp_cls_frac"] = np.full((N, 3), np.nan)
O["rt"] = np.array([int(g.get("rt", 0)) for g in G]); O["contained"] = np.array([bool(g.get("contained", False)) for g in G])
HO = {k: [] for k in ("ev", "plane", "u", "z", "q", "npix", "cls", "prob")}

ok = np.where(~O["skip"])[0]
Gok = [G[j] for j in ok]
with torch.no_grad():
    for bl in tg.batches(Gok, args["edge_budget"], False):
        F = [tg.featurize(Gok[j], False) for j in bl]
        b = tg.to(tg.collate(F))
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(b)
        v, ae, ce = tg.event_estimates(out, b)
        hc, sr, sc, _ = out
        ph = torch.softmax(hc.float(), 1).cpu().numpy(); ps = torch.sigmoid(sr.float()).cpu().numpy()
        pc = torch.softmax(sc.float(), 1).cpu().numpy()
        v, ae, ce = v.cpu().numpy(), ae.cpu().numpy(), ce.cpu().numpy()
        h0 = s0 = 0
        for r, j in enumerate(bl):
            g = Gok[j]; e = ok[j]
            xyz = g["s_xyz"].astype(np.float32); w = np.clip(g["s_w"], 0, None) + 1e-3
            c = (xyz * w[:, None]).sum(0) / w.sum()
            O["vtx"][e], O["aend"][e], O["cend"][e] = v[r] + c, ae[r] + c, ce[r] + c
            O["t_vtx"][e] = F[r]["ev"][0:3] + c; O["t_aend"][e] = F[r]["ev"][3:6] + c; O["t_cend"][e] = F[r]["ev"][6:9] + c
            nh, ns = len(g["h_u"]), len(xyz)
            phe, pse, pce = ph[h0:h0 + nh], ps[s0:s0 + ns], pc[s0:s0 + ns]
            q = np.clip(g["h_q"], 0, None)
            O["q_noise_frac"][e] = (q * (phe.argmax(1) == 0)).sum() / max(q.sum(), 1e-9)
            O["p_real_mean"][e] = pse.mean()
            sq = np.clip(g["s_q"], 0, None).sum(1) * pse
            O["sp_cls_frac"][e] = (sq[:, None] * pce).sum(0) / max(sq.sum(), 1e-9)
            if A.hits:
                HO["ev"].append(np.full(nh, e)); HO["plane"].append(g["h_plane"]); HO["u"].append(g["h_u"]); HO["z"].append(g["h_z"])
                HO["q"].append(g["h_q"]); HO["npix"].append(g["h_npix"]); HO["cls"].append(g["h_cls"]); HO["prob"].append(phe.astype(np.float16))
            h0 += nh; s0 += ns
if A.hits:
    O.update({"h_" + k: np.concatenate(v) for k, v in HO.items()})
np.savez(A.out, **O)
print("wrote", A.out, N, "events,", int(O["skip"].sum()), "skipped")
