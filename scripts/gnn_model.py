"""ELITPC GNN: model, graph features and prediction, importable without command-line arguments.

Same code as train_gnn.py (which is the training script); the state_dicts in runs/<run>/{best,last}.pt load here.
Used by notebooks/GNN_predict_resolution.ipynb; notebooks/GNN_model_and_training.ipynb explains it step by step.

    import gnn_model as gm
    model, args = gm.load_model("v1_geant", "best", device="cuda:0")
    P = gm.predict(model, graphs, args)          # per-event dict: vtx, aend, cend (mm, detector frame), truth, ...
"""
import os, sys, json, zlib, numpy as np, torch
import torch.nn as nn, torch.nn.functional as Fn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import RUNS
PV = np.array([[0.0, 1.0], [0.866025404, -0.5], [-0.866025404, -0.5]], np.float32)   # strip-coordinate unit vectors U, V, W
S = 50.0      # coordinate scale [mm]
OS = 10.0     # offset scale [mm]
HIT_CLASSES = ["noise", "alpha", "12C", "alpha (8Be)"]


# ------------------------------------------------------------------ data
def split_of(k, i):
    """train / val / test split from the (file id, chunk) of the graph's src: 80 / 10 / 10 %."""
    h = zlib.crc32(f"{k}_{i}".encode()) % 10
    return "test" if h == 0 else ("val" if h == 1 else "train")


def centroid(g):
    xyz = g["s_xyz"].astype(np.float32); w = np.clip(g["s_w"], 0, None) + 1e-3
    return (xyz * w[:, None]).sum(0) / w.sum()


def featurize(g, train=False, mirror=True, gain=True):
    """numpy graph -> dict of arrays: coordinates relative to the charge centroid, training targets, augmentation."""
    xyz = g["s_xyz"].astype(np.float32).copy()
    c = centroid(g)
    plane = g["h_plane"].astype(np.int64).copy(); u = g["h_u"].astype(np.float32).copy(); z = g["h_z"].astype(np.float32).copy()
    sq = g["s_q"].astype(np.float32).copy(); shit = g["s_hit"].astype(np.int64).copy(); res = g["s_res"].astype(np.float32).copy()
    vtx = g["vtx"].astype(np.float32).copy(); stops = g["trk_stop"].astype(np.float32).copy()
    if len(stops) == 0:                                   # unlabelled graph (data / build_infer.py)
        stops = np.zeros((1, 3), np.float32)
    hq = g["h_q"].astype(np.float32).copy()
    if train and mirror and np.random.rand() < 0.5:       # y -> -y: U -> U (u -> -u), V <-> W
        xyz[:, 1] *= -1; c = c * np.array([1, -1, 1], np.float32); vtx[1] *= -1; stops[:, 1] *= -1
        u = -u; plane = np.where(plane == 1, 2, np.where(plane == 2, 1, plane))
        sq = sq[:, [0, 2, 1]]; shit = shit[:, [0, 2, 1]]; res = -res
    if train and gain:                                    # global and per-plane gain jitter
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
    rt = g["rt"]
    a_end = stops[0]
    c_end = stops[1] if (rt == 1 and len(stops) > 1) else np.full(3, np.nan, np.float32)
    return dict(hx=hx, sx=sx, ep=ep, ef=ef, sh=shit, hy=g["h_cls"].astype(np.int64), sreal=real.astype(np.float32),
                scls=np.clip(g["s_cls"].astype(np.int64) - 1, 0, 2), off=np.concatenate([off_v, off_e], 1).astype(np.float32),
                regok=reg_ok, xyz_rel=srel.astype(np.float32),
                ev=np.concatenate([vtx - c, a_end - c, c_end - c]).astype(np.float32), cont=bool(g["contained"]), rt=rt)


def ncost(g):
    return g["e_pl"].shape[1] + 6 * len(g["s_xyz"]) + len(g["h_u"]) + len(g["s_xyz"])


def batches(G, budget, shuffle):
    """pack events into batches of at most `budget` edges (graph sizes vary by 100x)."""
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
    nh = np.cumsum([0] + [len(x["hx"]) for x in L])
    cat = lambda k: np.concatenate([x[k] for x in L])
    b = {k: cat(k) for k in ("hx", "sx", "ef", "hy", "sreal", "scls", "off", "regok", "xyz_rel")}
    b["ep"] = np.concatenate([x["ep"] + nh[j] for j, x in enumerate(L)], 1)
    b["sh"] = np.concatenate([x["sh"] + nh[j] for j, x in enumerate(L)])
    b["sbatch"] = np.concatenate([np.full(len(x["sx"]), j) for j, x in enumerate(L)])
    b["ev"] = np.stack([x["ev"] for x in L]); b["cont"] = np.array([x["cont"] for x in L])
    b["rt"] = np.array([x["rt"] for x in L]); b["n"] = len(L)
    return b


def to(b, dev):
    return {k: (torch.from_numpy(v).to(dev, non_blocking=True) if isinstance(v, np.ndarray) else v) for k, v in b.items()}


# ------------------------------------------------------------------ model
def mlp(i, o, h=None):
    h = h or o
    return nn.Sequential(nn.Linear(i, h), nn.SiLU(), nn.LayerNorm(h), nn.Linear(h, o))


class Conv(nn.Module):
    """gated edge-MLP message passing: m_ij = MLP([x_i, x_j, e_ij]) * sigmoid(gate); x_j += MLP([x_j, mean m])"""
    def __init__(s, h, de):
        super().__init__(); s.msg = mlp(2 * h + de, h); s.gate = nn.Linear(2 * h + de, 1); s.upd = mlp(2 * h, h)

    def forward(s, xs, xd, src, dst, ea):
        z = torch.cat([xs[src], xd[dst]] + ([ea] if ea is not None else []), 1)
        m = s.msg(z) * torch.sigmoid(s.gate(z))
        agg = torch.zeros(xd.shape[0], m.shape[1], device=m.device, dtype=m.dtype).index_add_(0, dst, m)
        deg = torch.zeros(xd.shape[0], 1, device=m.device, dtype=m.dtype).index_add_(0, dst, torch.ones_like(m[:, :1]))
        return xd + s.upd(torch.cat([xd, agg / deg.clamp(min=1)], 1))


class Net(nn.Module):
    """hit nodes (U/V/W) <-> spacepoint nodes; per iteration: hit-hit (in plane), hit -> SP, SP -> hit."""
    def __init__(s, h=128, n_it=5):
        super().__init__()
        s.eh, s.es = mlp(7, h), mlp(8, h)
        s.pl = nn.ModuleList([Conv(h, 2) for _ in range(n_it)])
        s.up = nn.ModuleList([Conv(h, 3) for _ in range(n_it)])
        s.dn = nn.ModuleList([Conv(h, 3) for _ in range(n_it)])
        s.hcls, s.sreal, s.scls, s.soff = mlp(h, 4, h), mlp(h, 1, h), mlp(h, 3, h), mlp(h, 6, h)

    def forward(s, b):
        xh, xs = s.eh(b["hx"]), s.es(b["sx"])
        ns = xs.shape[0]
        hit = b["sh"].reshape(-1)
        spi = torch.arange(ns, device=xs.device).repeat_interleave(3)
        pe = torch.eye(3, device=xs.device, dtype=xs.dtype)[torch.arange(3, device=xs.device).repeat(ns)]
        for k in range(len(s.pl)):
            xh = s.pl[k](xh, xh, b["ep"][0], b["ep"][1], b["ef"])
            xs = s.up[k](xh, xs, hit, spi, pe)
            xh = s.dn[k](xs, xh, spi, hit, pe)
        return s.hcls(xh), s.sreal(xs).squeeze(1), s.scls(xs), s.soff(xs)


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
def event_estimates(out, b, local_s=None, min_weight=None):
    """vertex / alpha end / 12C end = weighted mean of (SP position + predicted offset) over the event's SPs.
    Weights: p_real^2 (vertex), (p_real p_class)^2 (track ends).
    local_s [mm]: also divide the weights by (1 + |predicted offset| / local_s)^2, favouring SPs near the point
                  (error analysis: vertex 0.18 -> 0.11 mm, alpha-length sigma 0.74 -> 0.50 mm on Geant4 MC; check
                  on your sample, it is worse on the toy E9.85 'best' sample). None = as trained/validated.
    min_weight:   if the total weight of an event is below it, return NaN (e.g. no SP classified 12C) instead of
                  the charge centroid. None = training behaviour."""
    hc, sr, sc, so = out
    p = torch.sigmoid(sr.float()); pc = torch.softmax(sc.float(), 1); off = so.float() * OS
    x = b["xyz_rel"]; bi = b["sbatch"]; n = b["n"]
    def wmean(w, y, o):
        if local_s:
            w = w / (1 + o.norm(dim=1) / local_s) ** 2
        num = torch.zeros(n, 3, device=x.device).index_add_(0, bi, w[:, None] * y)
        den = torch.zeros(n, device=x.device).index_add_(0, bi, w)
        r = num / den.clamp(min=1e-6)[:, None]
        if min_weight is not None:
            r[den < min_weight] = float("nan")
        return r
    v = wmean(p ** 2, x + off[:, :3], off[:, :3])
    ae = wmean((p * pc[:, 0]) ** 2, x + off[:, 3:], off[:, 3:])
    ce = wmean((p * pc[:, 1]) ** 2, x + off[:, 3:], off[:, 3:])
    return v, ae, ce


def meanshift(y, w, h=2.0, n_seeds=25, iters=25):
    """modes of a weighted 3D point cloud (weighted mean-shift, Gaussian kernel h [mm]); list of (position, density),
    densest first."""
    if len(y) == 0 or w.sum() <= 0:
        return []
    keep = w > 1e-4 * w.max(); y, w = y[keep], w[keep]
    seeds = y[np.argsort(-w)[:n_seeds]].copy()
    for _ in range(iters):
        k = w[None, :] * np.exp(-0.5 * ((seeds[:, None, :] - y[None, :, :]) ** 2).sum(-1) / h ** 2)
        seeds = (k @ y) / np.maximum(k.sum(1, keepdims=True), 1e-12)
    dens = (w[None, :] * np.exp(-0.5 * ((seeds[:, None, :] - y[None, :, :]) ** 2).sum(-1) / h ** 2)).sum(1)
    modes = []
    for j in np.argsort(-dens):
        if all(np.linalg.norm(seeds[j] - m) > h for m, _ in modes):
            modes.append((seeds[j], dens[j]))
    return modes


def estimate_A(xyz, p, pc, off, sq, s_v=5.0, s_e=3.0, h=2.0, min_w=0.05):
    """Improved event estimator (error_analysis/REPORT.md plan A + mode seeking; no retraining). One event, numpy.
    Every SP votes for the vertex (SP + vertex offset) and for its own track end (SP + end offset).
    1. local weighting: weights (p_real^2, (p_real p_class)^2) / (1 + |offset| / s)^2, s = 5 mm vertex, 3 mm ends;
    2. the estimate is the densest mode of the votes (mean-shift), not their mean: a group of confidently
       mis-classified SPs (e.g. a 12C labelled alpha on data) forms its own weaker mode instead of pulling the point;
    3. 12C fallback: no 12C-class SPs and not 8Be-like (8Be-alpha share of real-SP charge < 0.2) -> the 12C end is
       the strongest other alpha-vote mode within 25 mm of the vertex. Otherwise the 12C end is NaN.
    Returns vertex, alpha end, 12C end (absolute, mm)."""
    yv, ye = xyz + off[:, :3], xyz + off[:, 3:]
    lv = (1 + np.linalg.norm(off[:, :3], axis=1) / s_v) ** 2; le = (1 + np.linalg.norm(off[:, 3:], axis=1) / s_e) ** 2
    wv, wa, wc = p ** 2 / lv, (p * pc[:, 0]) ** 2 / le, (p * pc[:, 1]) ** 2 / le
    nan = np.full(3, np.nan)
    mv = meanshift(yv, wv, h); v = mv[0][0] if mv else nan
    ma = meanshift(ye, wa, h); a = ma[0][0] if ma else nan
    mc = meanshift(ye, wc, h); c = mc[0][0] if (mc and wc.sum() >= 0.2 * min_w) else nan
    if not np.isfinite(c[0]):
        q = np.clip(sq, 0, None).sum(1) * p; real = p > 0.5
        sh8 = (q * (pc.argmax(1) == 2))[real].sum() / max(q[real].sum(), 1e-9)
        if sh8 < 0.2:
            cand = [m for m, d in ma[1:] if np.linalg.norm(m - v) < 25 and np.linalg.norm(m - a) > 3 * h]
            if cand:
                c = cand[0]
    return v, a, c


def be_ends(xyz, p, pc, off, s_e=3.0, h=2.0, min_w=0.05, sep=8.0, min_frac=0.1):
    """ends of the two alpha tracks from the 8Be breakup (12C(g,a)8Be -> 3 alpha), one event, numpy: the two densest
    well-separated (> sep mm) modes of the track-end votes of SPs classified 8Be-alpha (weights as in estimate_A).
    The second mode needs >= min_frac of the first's density. Returns (2, 3), NaN where not found."""
    out = np.full((2, 3), np.nan)
    le = (1 + np.linalg.norm(off[:, 3:], axis=1) / s_e) ** 2
    w = (p * pc[:, 2]) ** 2 / le
    if w.sum() < min_w:
        return out
    modes = meanshift(xyz + off[:, 3:], w, h, n_seeds=80)
    if modes:
        out[0] = modes[0][0]
        for m, d in modes[1:]:
            if np.linalg.norm(m - out[0]) > sep and d >= min_frac * modes[0][1]:
                out[1] = m; break
    return out


# ------------------------------------------------------------------ inference
def load_model(run, ckpt="best", device="cuda:0"):
    args = json.load(open(f"{RUNS}/{run}/args.json"))
    model = Net(args["hidden"], args["iters"]).to(device)
    model.load_state_dict(torch.load(f"{RUNS}/{run}/{ckpt}.pt", map_location=device, weights_only=True))
    model.eval()
    return model, args


@torch.no_grad()
def predict(model, G, budget=400000, hits=False, local_s=None, min_weight=0.05, estimator="A", **est_kw):
    """run the model on a list of graphs. Returns one row per graph (skipped graphs: NaN):
    src, skip, vtx / aend / cend (mm, detector frame), t_vtx / t_aend / t_cend (truth stored in the graph, if any),
    rt, contained, sp_cls_frac (charge share alpha / 12C / 8Be-alpha), bend (N, 2, 3): the two 8Be-alpha track ends
    (estimator A; NaN if none), t_stops / t_pid: all true track ends (MC). hits=True adds per-hit h_* arrays.
    local_s, min_weight: see event_estimates. A track end whose class has a total weight < min_weight (e.g. no SP
    classified 12C) is NaN rather than the charge centroid.
    estimator="A" (default): estimate_A (local weighting + mode seeking + 12C fallback), see error_analysis/REPORT.md;
    "E0": the weighted mean used during training/validation (local_s / min_weight apply to E0 only)."""
    dev = next(model.parameters()).device
    N = len(G)
    skip = np.array([bool(g.get("skip", False)) or "s_xyz" not in g for g in G])
    O = dict(src=[g["src"] for g in G], skip=skip, rt=np.array([int(g.get("rt", 0)) for g in G]),
             contained=np.array([bool(g.get("contained", False)) for g in G]),
             n_sp=np.array([len(g["s_xyz"]) if "s_xyz" in g else g.get("n_sp", 0) for g in G]))
    for k in ("vtx", "aend", "cend", "t_vtx", "t_aend", "t_cend", "sp_cls_frac"):
        O[k] = np.full((N, 3), np.nan, np.float32)
    O["q_noise_frac"] = np.full(N, np.nan); O["p_real_mean"] = np.full(N, np.nan)
    O["bend"] = np.full((N, 2, 3), np.nan, np.float32)        # 8Be-alpha track ends (estimator A only)
    O["t_stops"] = [np.asarray(g.get("trk_stop", np.zeros((0, 3))), float) for g in G]   # all true track ends
    O["t_pid"] = [np.asarray(g.get("trk_pid", np.zeros(0)), int) for g in G]
    H = {k: [] for k in ("ev", "plane", "u", "z", "q", "cls", "prob")}
    ok = np.where(~skip)[0]; Gok = [G[j] for j in ok]
    for bl in batches(Gok, budget, False):
        F = [featurize(Gok[j]) for j in bl]
        b = to(collate(F), dev)
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            out = model(b)
        v, ae, ce = (x.cpu().numpy() for x in event_estimates(out, b, local_s, min_weight))
        so = out[3].float().cpu().numpy() * OS
        ph = torch.softmax(out[0].float(), 1).cpu().numpy(); ps = torch.sigmoid(out[1].float()).cpu().numpy()
        pc = torch.softmax(out[2].float(), 1).cpu().numpy()
        h0 = s0 = 0
        for r, j in enumerate(bl):
            g = Gok[j]; e = ok[j]; c = centroid(g)
            O["vtx"][e], O["aend"][e], O["cend"][e] = v[r] + c, ae[r] + c, ce[r] + c
            if estimator == "A":
                ns_ = len(g["s_xyz"])
                O["vtx"][e], O["aend"][e], O["cend"][e] = estimate_A(
                    g["s_xyz"].astype(float), ps[s0:s0 + ns_].astype(float), pc[s0:s0 + ns_].astype(float),
                    so[s0:s0 + ns_].astype(float), g["s_q"], **est_kw)
                O["bend"][e] = be_ends(g["s_xyz"].astype(float), ps[s0:s0 + ns_].astype(float),
                                       pc[s0:s0 + ns_].astype(float), so[s0:s0 + ns_].astype(float))
            q = np.clip(g["h_q"], 0, None)
            O["q_noise_frac"][e] = (q * (ph[h0:h0 + len(g["h_u"])].argmax(1) == 0)).sum() / max(q.sum(), 1e-9)
            O["p_real_mean"][e] = ps[s0:s0 + len(g["s_xyz"])].mean()
            if len(g["trk_stop"]):
                O["t_vtx"][e], O["t_aend"][e], O["t_cend"][e] = F[r]["ev"][0:3] + c, F[r]["ev"][3:6] + c, F[r]["ev"][6:9] + c
            nh, ns = len(g["h_u"]), len(g["s_xyz"])
            sq = np.clip(g["s_q"], 0, None).sum(1) * ps[s0:s0 + ns]
            O["sp_cls_frac"][e] = (sq[:, None] * pc[s0:s0 + ns]).sum(0) / max(sq.sum(), 1e-9)
            if hits:
                for k, x in (("ev", np.full(nh, e)), ("plane", g["h_plane"]), ("u", g["h_u"]), ("z", g["h_z"]),
                             ("q", g["h_q"]), ("cls", g["h_cls"]), ("prob", ph[h0:h0 + nh].astype(np.float16))):
                    H[k].append(x)
            h0 += nh; s0 += ns
    if hits:
        O.update({"h_" + k: np.concatenate(v) for k, v in H.items()})
    return O
