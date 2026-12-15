"""Shared loaders for the GNN-vs-TPCReco comparison (MC E9.78 'best' and data run 2022-08-22T22:03)."""
import sys, numpy as np
CR = "/home/jovyan/TPCReco/claude_results"
sys.path.insert(0, f"{CR}/ml_gnn/scripts"); sys.path.insert(0, f"{CR}/deco_usecases")
import sp_study as ss
from use_reco_analysis import load as load_tt
ZSHIFT = ss.SHIFT_MM     # TPCReco runs on the RAW image: its z includes the 7.7-cell AGET delay


def _v(R, p, sh=ZSHIFT):
    return np.stack([R["x" + p], R["y" + p], R["z" + p] - sh], 1)


def mc(run="v0_mirror", E="9.78", var="best", chunks=range(4)):
    """one row per generated MC event: truth, TPCReco (NaN if not type 3) and GNN (NaN if skipped).
    E9.78 'best' (4 chunks) = the main comparison sample; other (E, var) use infer/E<E>_c<c>_<var>_<run>.npz."""
    out = []
    for c in chunks:
        d = np.load(f"{CR}/ml_gnn/infer/mc_{run}.npz" if (E, var) == ("9.78", "best") else f"{CR}/ml_gnn/infer/E{E}_c{c}_{var}_{run}.npz")
        t = dict(np.load(f"{CR}/mcdata/mc/E{E}_c{c}_truth.npz")); n = len(t["rt"])
        o = dict(chunk=np.full(n, c), i=np.arange(n), rt=t["rt"], t_vtx=t["vtx"], t_aend=t["a_stop"], t_cend=t["c_stop"])
        o["cont"] = np.array([ss.inside(t["vtx"][j]) and ss.inside(t["a_stop"][j]) and ss.inside(t["c_stop"][j]) for j in range(n)])
        R = load_tt(f"{CR}/mcdata/reco/E{E}_c{c}_{var}/TrackTree_E{E}_c{c}_{var}.root"); ids = R["eventId"].astype(int)
        for k in ("r_vtx", "r_aend", "r_cend"):
            o[k] = np.full((n, 3), np.nan)
        ok = R["eventType"] == 3
        o["r_vtx"][ids[ok]] = _v(R, "Vtx")[ok]; o["r_aend"][ids[ok]] = _v(R, "AlphaEnd")[ok]; o["r_cend"][ids[ok]] = _v(R, "CarbonEnd")[ok]
        o["r_alphaRange"] = np.full(n, np.nan); o["r_alphaRange"][ids[ok]] = R["alphaRange"][ok]
        s = d["src"][:, 1] == c; j = d["src"][s, 2]
        for k, kk in (("g_vtx", "vtx"), ("g_aend", "aend"), ("g_cend", "cend")):
            o[k] = np.full((n, 3), np.nan); o[k][j] = np.where(d["skip"][s][:, None], np.nan, d[kk][s])
        for k in ("sp_cls_frac",):
            o["g_" + k] = np.full((n, 3), np.nan); o["g_" + k][j] = d[k][s]
        out.append(o)
    return {k: np.concatenate([o[k] for o in out]) for k in out[0]}


def data(run="v0_mirror"):
    """one row per data event in mcdata/data/img_k (real alpha+C candidates): TPCReco + GNN + cleaning flags."""
    d = np.load(f"{CR}/ml_gnn/infer/data_{run}.npz")
    C = dict(np.load(f"{CR}/ml_gnn/quality/clean_data.npz"))
    out = []
    for k in range(10):
        R = dict(np.load(f"{CR}/mcdata/data/rows_{k}.npz")); n = len(R["eventId"])
        o = dict(file=np.full(n, k), i=np.arange(n), r_vtx=_v(R, "Vtx"), r_aend=_v(R, "AlphaEnd"), r_cend=_v(R, "CarbonEnd"),
                 r_alphaRange=R["alphaRange"], r_type=R["eventType"], r_cosTheta=R["cosTheta"])
        s = d["src"][:, 1] == k; j = d["src"][s, 2]
        for kk in ("vtx", "aend", "cend", "sp_cls_frac"):
            o["g_" + kk] = np.full((n, 3), np.nan); o["g_" + kk][j] = np.where(d["skip"][s][:, None], np.nan, d[kk][s])
        o["g_q_noise_frac"] = np.full(n, np.nan); o["g_q_noise_frac"][j] = d["q_noise_frac"][s]
        sel = C["fidx"] == k; o["keep"] = np.zeros(n, bool); o["keep"][C["i"][sel]] = C["keep_eval"][sel]
        out.append(o)
    return {k: np.concatenate([o[k] for o in out]) for k in out[0]}


def length(a, b):
    return np.linalg.norm(a - b, axis=1)


def cos_beam(v, e):
    d = e - v
    return d[:, 0] / np.linalg.norm(d, axis=1)
