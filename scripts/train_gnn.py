"""GNN v0 for ELITPC: NuGraph2-style hybrid graph (U/V/W hit nodes + spacepoint nexus nodes).

  train_gnn.py --name RUN --gpu 0 [--hidden 128 --iters 5 --epochs 60 --mirror 1 --gain 1 --variants 12]

Inputs: graphs/g_<file>_<variant>.pkl (build_graphs.py).  Split by event (file, i) hash: 80 % train (all noise
variants), 10 % val, 10 % test (variant 0 only = the stored observation).

Symmetries / augmentation
  * translation invariance: every coordinate is taken relative to the event's charge-weighted spacepoint
    centroid (x, y, z); targets are offsets (vertex - SP, track end - SP), so they are translation invariant too.
  * no rotation: the angles to the beam (x) and drift (z) axes change how events look and carry physics.
  * y-mirror (y -> -y, p = 0.5): maps U -> U (u -> -u), V <-> W (u -> -u); it keeps the angles to the beam
    and drift axes (phi -> -phi), so it is a physics-preserving symmetry of the detector (up to the 0.75 mm
    V/W strip-grid offset).
  * gain jitter: global x exp(N(0, 0.1)), per plane x exp(N(0, 0.05)) on all charges.
  * noise: 12 variants of each event with different real-data noise events (offline, build_graphs.py).
Heads
  hit class (4: noise, primary alpha, 12C, alpha from 8Be); SP real/ghost (real = within 3 mm of a SimHit);
  SP class of real SPs (3); SP offsets to the vertex and to its own track end (real SPs, contained events).
Event estimates: vertex = sum_SP p_real (x + off_v) / sum p_real; track end of class c = same with
p_real * p(c) weights.
"""
import os, sys, glob, json, time, pickle, argparse, zlib, numpy as np, torch
import torch.nn as nn, torch.nn.functional as Fn

ap = argparse.ArgumentParser()
ap.add_argument("--name", required=True); ap.add_argument("--gpu", type=int, default=0)
ap.add_argument("--hidden", type=int, default=128); ap.add_argument("--iters", type=int, default=5)
ap.add_argument("--epochs", type=int, default=60); ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--mirror", type=int, default=1); ap.add_argument("--gain", type=int, default=1)
ap.add_argument("--variants", type=int, default=12); ap.add_argument("--edge_budget", type=int, default=400000)
ap.add_argument("--workers", type=int, default=8); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--graphs", default="graphs")  # comma-separated graph directories under ml_gnn/ (v1: graphs_v1)
ap.add_argument("--select", default="loss")    # checkpoint selection on validation: loss (sum of losses) | pos (vtx + aend medians)
ap.add_argument("--eval_only", type=int, default=0)  # 1: evaluate best.pt and last.pt on test, no training
a = ap.parse_args()
B = "/home/jovyan/TPCReco/claude_results/ml_gnn"
OUT = f"{B}/runs/{a.name}"; os.makedirs(OUT, exist_ok=True)
torch.manual_seed(a.seed); np.random.seed(a.seed)
dev = torch.device(f"cuda:{a.gpu}")
PV = np.array([[0.0, 1.0], [0.866025404, -0.5], [-0.866025404, -0.5]], np.float32)
S = 50.0      # coordinate scale [mm]
OS = 10.0     # offset scale [mm]


# ------------------------------------------------------------------ data
def split_of(k, i):
    h = zlib.crc32(f"{k}_{i}".encode()) % 10
    return "test" if h == 0 else ("val" if h == 1 else "train")


def load():
    D = {"train": [], "val": [], "test": []}
    files = sorted(f for d in a.graphs.split(",") for f in glob.glob(f"{B}/{d}/g_*_*.pkl"))
    for f in files:
        k, v = (int(x) for x in os.path.basename(f)[2:-4].split("_"))
        if v >= a.variants:
            continue
        for g in pickle.load(open(f, "rb")):
            s = split_of(g["src"][0], g["src"][1])     # src[0] = file id (v0: k; v1: 100 + k)
            if s == "train" or v == 0:
                D[s].append(g)
        if a.limit and len(D["train"]) > a.limit:
            break
    return D


def featurize(g, train):
    """numpy graph -> dict of arrays (relative coords, augmentation)."""
    xyz = g["s_xyz"].astype(np.float32).copy()
    w = np.clip(g["s_w"], 0, None) + 1e-3
    c = (xyz * w[:, None]).sum(0) / w.sum()
    plane = g["h_plane"].astype(np.int64).copy(); u = g["h_u"].astype(np.float32).copy(); z = g["h_z"].astype(np.float32).copy()
    sq = g["s_q"].astype(np.float32).copy(); shit = g["s_hit"].astype(np.int64).copy(); res = g["s_res"].astype(np.float32).copy()
    vtx = g["vtx"].astype(np.float32).copy(); stops = g["trk_stop"].astype(np.float32).copy()
    hq = g["h_q"].astype(np.float32).copy()
    mir = train and a.mirror and np.random.rand() < 0.5
    if mir:
        xyz[:, 1] *= -1; c = c * np.array([1, -1, 1], np.float32); vtx[1] *= -1; stops[:, 1] *= -1
        u = -u; plane = np.where(plane == 1, 2, np.where(plane == 2, 1, plane))
        sq = sq[:, [0, 2, 1]]; shit = shit[:, [0, 2, 1]]; res = -res
    if train and a.gain:
        gp = np.exp(np.random.normal(0, 0.05, 3)).astype(np.float32) * np.float32(np.exp(np.random.normal(0, 0.1)))
        hq = hq * gp[plane]; sq = sq * gp[None, :]
    urel = u - (PV[plane] @ c[:2]); zrel = z - c[2]
    hx = np.concatenate([np.stack([urel / S, zrel / S, np.log1p(np.clip(hq, 0, None) / 100), g["h_npix"] / 5.0], 1),
                         np.eye(3, dtype=np.float32)[plane]], 1).astype(np.float32)
    srel = xyz - c
    sx = np.concatenate([srel / S, np.log1p(np.clip(sq, 0, None) / 100), np.log1p(np.clip(g["s_w"], 0, None) / 100)[:, None],
                         (res / 1.5)[:, None]], 1).astype(np.float32)
    ep = g["e_pl"].astype(np.int64)
    ef = np.stack([(urel[ep[1]] - urel[ep[0]]) / 5.0, (zrel[ep[1]] - zrel[ep[0]]) / 5.0], 1).astype(np.float32)
    real = (g["s_d"] < 3.0)
    trk = g["s_trk"].astype(np.int64)
    off_v = (vtx[None, :] - xyz) / OS
    off_e = (stops[np.clip(trk, 0, len(stops) - 1)] - xyz) / OS
    reg_ok = real & bool(g["contained"])
    # event-level truth (relative), for metrics
    rt = g["rt"]; pid = g["trk_pid"]
    a_end = stops[0]
    c_end = stops[1] if (rt == 1 and len(stops) > 1) else np.full(3, np.nan, np.float32)
    return dict(hx=hx, sx=sx, ep=ep, ef=ef, sh=shit, hy=g["h_cls"].astype(np.int64), sreal=real.astype(np.float32),
                scls=np.clip(g["s_cls"].astype(np.int64) - 1, 0, 2), off=np.concatenate([off_v, off_e], 1).astype(np.float32),
                regok=reg_ok, xyz_rel=srel.astype(np.float32),
                ev=np.concatenate([vtx - c, a_end - c, c_end - c]).astype(np.float32), cont=bool(g["contained"]), rt=rt)


def ncost(g):
    return g["e_pl"].shape[1] + 6 * len(g["s_xyz"]) + len(g["h_u"]) + len(g["s_xyz"])


class DS(torch.utils.data.Dataset):
    def __init__(s, G, train): s.G, s.train = G, train
    def __len__(s): return len(s.G)
    def __getitem__(s, j): return featurize(s.G[j], s.train)


def batches(G, budget, shuffle):
    idx = np.random.permutation(len(G)) if shuffle else np.arange(len(G))
    out, cur, c = [], [], 0
    for j in idx:
        cj = ncost(G[j])
        if cur and c + cj > budget:
            out.append(cur); cur, c = [], 0
        cur.append(int(j)); c += cj
    if cur:
        out.append(cur)
    return out


def collate(L):
    nh = np.cumsum([0] + [len(x["hx"]) for x in L]); ns = np.cumsum([0] + [len(x["sx"]) for x in L])
    cat = lambda k: np.concatenate([x[k] for x in L])
    b = {k: cat(k) for k in ("hx", "sx", "ef", "hy", "sreal", "scls", "off", "regok", "xyz_rel")}
    b["ep"] = np.concatenate([x["ep"] + nh[j] for j, x in enumerate(L)], 1)
    b["sh"] = np.concatenate([x["sh"] + nh[j] for j, x in enumerate(L)])
    b["sbatch"] = np.concatenate([np.full(len(x["sx"]), j) for j, x in enumerate(L)])
    b["ev"] = np.stack([x["ev"] for x in L]); b["cont"] = np.array([x["cont"] for x in L])
    b["rt"] = np.array([x["rt"] for x in L]); b["n"] = len(L)
    return b


# ------------------------------------------------------------------ model
def mlp(i, o, h=None):
    h = h or o
    return nn.Sequential(nn.Linear(i, h), nn.SiLU(), nn.LayerNorm(h), nn.Linear(h, o))


class Conv(nn.Module):
    """gated edge-MLP message passing: m_ij = MLP([x_i, x_j, e_ij]) * sigmoid(gate); x_j += MLP([x_j, sum m])"""
    def __init__(s, h, de):
        super().__init__(); s.msg = mlp(2 * h + de, h); s.gate = nn.Linear(2 * h + de, 1); s.upd = mlp(2 * h, h)
    def forward(s, xs, xd, src, dst, ea):
        z = torch.cat([xs[src], xd[dst]] + ([ea] if ea is not None else []), 1)
        m = s.msg(z) * torch.sigmoid(s.gate(z))
        agg = torch.zeros(xd.shape[0], m.shape[1], device=m.device, dtype=m.dtype).index_add_(0, dst, m)
        deg = torch.zeros(xd.shape[0], 1, device=m.device, dtype=m.dtype).index_add_(0, dst, torch.ones_like(m[:, :1]))
        return xd + s.upd(torch.cat([xd, agg / deg.clamp(min=1)], 1))


class Net(nn.Module):
    def __init__(s, h, n_it):
        super().__init__()
        s.eh, s.es = mlp(7, h), mlp(8, h)
        s.pl = nn.ModuleList([Conv(h, 2) for _ in range(n_it)])
        s.up = nn.ModuleList([Conv(h, 3) for _ in range(n_it)])
        s.dn = nn.ModuleList([Conv(h, 3) for _ in range(n_it)])
        s.hcls, s.sreal, s.scls, s.soff = mlp(h, 4, h), mlp(h, 1, h), mlp(h, 3, h), mlp(h, 6, h)

    def forward(s, b):
        xh, xs = s.eh(b["hx"]), s.es(b["sx"])
        ns = xs.shape[0]
        hit = b["sh"].reshape(-1)                                   # (3 ns): U, V, W hit of each SP
        spi = torch.arange(ns, device=xs.device).repeat_interleave(3)
        pe = torch.eye(3, device=xs.device, dtype=xs.dtype)[torch.arange(3, device=xs.device).repeat(ns)]
        for k in range(len(s.pl)):
            xh = s.pl[k](xh, xh, b["ep"][0], b["ep"][1], b["ef"])
            xs = s.up[k](xh, xs, hit, spi, pe)
            xh = s.dn[k](xs, xh, spi, hit, pe)
        return s.hcls(xh), s.sreal(xs).squeeze(1), s.scls(xs), s.soff(xs)


# ------------------------------------------------------------------ train / eval
def to(b):
    return {k: (torch.from_numpy(v).to(dev, non_blocking=True) if isinstance(v, np.ndarray) else v) for k, v in b.items()}


def losses(out, b):
    hc, sr, sc, so = out
    lh = Fn.cross_entropy(hc.float(), b["hy"])
    lr = Fn.binary_cross_entropy_with_logits(sr.float(), b["sreal"])
    r = b["sreal"] > 0.5
    lc = Fn.cross_entropy(sc.float()[r], b["scls"][r]) if r.any() else sr.sum() * 0
    m = b["regok"]
    lo = Fn.smooth_l1_loss(so.float()[m], b["off"][m], beta=0.1) if m.any() else sr.sum() * 0
    return lh, lr, lc, lo


@torch.no_grad()
def event_estimates(out, b):
    hc, sr, sc, so = out
    p = torch.sigmoid(sr.float()); pc = torch.softmax(sc.float(), 1); off = so.float() * OS
    x = b["xyz_rel"]; bi = b["sbatch"]; n = b["n"]
    def wmean(w, y):
        num = torch.zeros(n, 3, device=x.device).index_add_(0, bi, w[:, None] * y)
        den = torch.zeros(n, device=x.device).index_add_(0, bi, w)
        return num / den.clamp(min=1e-6)[:, None]
    v = wmean(p ** 2, x + off[:, :3])
    ae = wmean((p * pc[:, 0]) ** 2, x + off[:, 3:])
    ce = wmean((p * pc[:, 1]) ** 2, x + off[:, 3:])
    return v, ae, ce


@torch.no_grad()
def evaluate(model, G, budget, dump=None):
    model.eval()
    tot = np.zeros(4); n = 0
    hy, hp, sy, sp_, V, AE, CE, T, CONT, RT = [], [], [], [], [], [], [], [], [], []
    for bl in batches(G, budget, False):
        b = to(collate([featurize(G[j], False) for j in bl]))
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(b)
        tot += np.array([x.item() for x in losses(out, b)]); n += 1
        hy.append(b["hy"].cpu()); hp.append(out[0].float().argmax(1).cpu())
        sy.append(b["sreal"].cpu()); sp_.append(torch.sigmoid(out[1].float()).cpu())
        v, ae, ce = event_estimates(out, b)
        V.append(v.cpu()); AE.append(ae.cpu()); CE.append(ce.cpu()); T.append(b["ev"].cpu()); CONT.append(b["cont"]); RT.append(b["rt"])
    hy, hp, sy, sp_ = (torch.cat(x).numpy() for x in (hy, hp, sy, sp_))
    V, AE, CE, T, CONT, RT = (torch.cat(x).cpu().numpy() for x in (V, AE, CE, T, CONT, RT))
    if dump:
        np.savez(dump, V=V, AE=AE, CE=CE, T=T, CONT=CONT, RT=RT)
    m = CONT.astype(bool)
    dv = np.linalg.norm(V - T[:, 0:3], axis=1)[m]; da = np.linalg.norm(AE - T[:, 3:6], axis=1)[m]
    la_p = np.linalg.norm(AE - V, axis=1)[m]; la_t = np.linalg.norm(T[:, 3:6] - T[:, 0:3], axis=1)[m]
    o = m & (RT == 1)
    dc = np.linalg.norm(CE - T[:, 6:9], axis=1)[o]
    lc_p = np.linalg.norm(CE - V, axis=1)[o]; lc_t = np.linalg.norm(T[:, 6:9] - T[:, 0:3], axis=1)[o]
    from sklearn.metrics import roc_auc_score
    rob = lambda x: 0.7413 * np.subtract(*np.percentile(x, [75, 25]))
    res = dict(loss=(tot / max(n, 1)).tolist(), hit_acc=float((hy == hp).mean()),
               hit_acc_cls=[float((hp[hy == c] == c).mean()) if (hy == c).any() else None for c in range(4)],
               ghost_auc=float(roc_auc_score(sy, sp_)) if 0 < sy.mean() < 1 else None,
               ghost_acc=float(((sp_ > 0.5) == (sy > 0.5)).mean()),
               vtx_med=float(np.median(dv)), vtx_68=float(np.percentile(dv, 68)),
               aend_med=float(np.median(da)), aend_68=float(np.percentile(da, 68)),
               alen_bias=float(np.median(la_p - la_t)), alen_res=float(rob(la_p - la_t)),
               cend_med=float(np.median(dc)) if len(dc) else None,
               clen_bias=float(np.median(lc_p - lc_t)) if len(dc) else None, clen_res=float(rob(lc_p - lc_t)) if len(dc) else None,
               n_events=int(len(T)), n_contained=int(m.sum()))
    return res


def main():
    t0 = time.time()
    if a.eval_only:
        a.variants = 1
        D = load()
        model = Net(a.hidden, a.iters).to(dev)
        for ck in ("best", "last"):
            model.load_state_dict(torch.load(f"{OUT}/{ck}.pt"))
            r = evaluate(model, D["test"], a.edge_budget, dump=f"{OUT}/test_{ck}_events.npz")
            json.dump(r, open(f"{OUT}/test_{ck}.json", "w"), indent=1)
            print(ck, "TEST", json.dumps(r), flush=True)
        return
    D = load()
    print({k: len(v) for k, v in D.items()}, f"load {time.time() - t0:.0f}s", flush=True)
    model = Net(a.hidden, a.iters).to(dev)
    print("params", sum(p.numel() for p in model.parameters()), flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    nb = len(batches(D["train"], a.edge_budget, True))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.epochs * nb + 10, pct_start=0.05)
    ds = DS(D["train"], True)
    best = 1e9
    json.dump(vars(a), open(f"{OUT}/args.json", "w"))
    log = open(f"{OUT}/log.jsonl", "a")
    for ep in range(a.epochs):
        model.train(); te = time.time()
        bl = batches(D["train"], a.edge_budget, True)
        dl = torch.utils.data.DataLoader(bl, batch_size=None, shuffle=False, num_workers=a.workers,
                                         collate_fn=lambda idx: collate([ds[j] for j in idx]), persistent_workers=False, prefetch_factor=4 if a.workers else None)
        tl = np.zeros(4); nbt = 0
        torch.cuda.reset_peak_memory_stats(dev)
        for b in dl:
            b = to(b)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(b)
            L = losses(out, b)
            loss = L[0] + L[1] + L[2] + L[3]
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if sched.last_epoch < sched.total_steps - 1:  # batch count varies per epoch (edge-budget packing)
                sched.step()
            tl += np.array([x.item() for x in L]); nbt += 1
        r = evaluate(model, D["val"], a.edge_budget)
        r.update(epoch=ep, train_loss=(tl / nbt).tolist(), time=time.time() - te, lr=sched.get_last_lr()[0],
                 peak_mem_gb=torch.cuda.max_memory_allocated(dev) / 1e9)
        log.write(json.dumps(r) + "\n"); log.flush()
        print(f"ep {ep:3d} {r['time']:.0f}s train {sum(r['train_loss']):.3f} val {sum(r['loss']):.3f} hit {r['hit_acc']:.3f} "
              f"ghostAUC {r['ghost_auc']:.3f} vtx {r['vtx_med']:.2f} aend {r['aend_med']:.2f} alen {r['alen_bias']:+.2f}/{r['alen_res']:.2f} "
              f"cend {r['cend_med']:.2f} mem {r['peak_mem_gb']:.1f}GB", flush=True)
        score = sum(r["loss"]) if a.select == "loss" else r["vtx_med"] + r["aend_med"]
        if score < best:
            best = score; torch.save(model.state_dict(), f"{OUT}/best.pt")
        torch.save(model.state_dict(), f"{OUT}/last.pt")
    model.load_state_dict(torch.load(f"{OUT}/best.pt"))
    r = evaluate(model, D["test"], a.edge_budget)
    json.dump(r, open(f"{OUT}/test.json", "w"), indent=1)
    print("TEST", json.dumps(r), flush=True)


if __name__ == "__main__":
    main()
