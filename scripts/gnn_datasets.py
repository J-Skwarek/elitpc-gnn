"""Datasets for GNN inference: graphs + (optional) truth + (optional) TPCReco on the same events.

    import gnn_datasets as gd
    G, meta = gd.load_graphs("geant130_test")              # list of graphs, dataset description
    T = gd.truth_and_reco(meta, P)                         # P = gnn_model.predict(...); arrays aligned with P rows

A dataset is a preset name (see PRESETS) or a dict with the same keys. Keys:
  graphs   list of glob patterns of graph pickles (absolute, or relative to the working area paths.WORK)
  images   instead of graphs: an (N, 3, 256, 512) .npy image file (raw ADC, strip x time cell, sections summed), or
           a .npz file with the array under the key "images"; graphs are built with build_infer.py and cached in
           <WORK>/infer/custom_<name>.pkl
  geom     "130" (130 mbar / 1764 V) or "190" (190 mbar / 3332 V): spacepoint geometry and UVWT drift velocity
  split    "test" / "val" / "train" / None: keep only that training split (labelled MC graphs)
  truth    "graph" (truth stored in the labelled graphs), "cnnref" (resources/TPCReco_MC_final_sample.root),
           "E9.78" (mcdata/mc/E9.78_c*_truth.npz) or None (real data)
  tpcreco  "cnnref", "E9.78", "data" or None: TPCReco result for the same events
"""
import os, sys, glob, pickle, subprocess, numpy as np
from paths import WORK as B
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import CR, REPO, SCRIPTS, geometry
VDRIFT = {"130": 5.0, "190": 6.46}          # mm/us (geometry files), for the UVWT conversion
ZSHIFT = {"130": 1.54, "190": 0.0}          # TPCReco z offset subtracted at 130 mbar (AGET delay, sp_study.SHIFT_MM)

PRESETS = {
    # examples shipped with the repository (examples/): 190 mbar Geant4 MC test-split events, no noise; use the g190 model
    "example190": dict(desc="example: 100 events of the 190 mbar Geant4 test split (g190 conditions), labelled graphs with truth",
                       graphs=[os.path.join(REPO, "examples", "g190_test100_graphs.pkl")], geom="190", split=None, truth="graph", tpcreco=None),
    "example190_images": dict(desc="example: raw images of the first 20 of those events; graphs are built from the images (no truth)",
                              images=os.path.join(REPO, "examples", "g190_test20_images.npz"), geom="190", split=None, truth=None, tpcreco=None),
    "geant130_test": dict(desc="130 mbar Geant4 MC (v1g), test split, flat Eγ 8.5–11.5 MeV, both reactions, real noise",
                          graphs=["graphs_v1g/g_*_0.pkl"], geom="130", split="test", truth="graph", tpcreco=None),
    "toy130_test": dict(desc="130 mbar toy-ionisation MC with straggling (v1), test split",
                        graphs=["graphs_v1/g_*_0.pkl"], geom="130", split="test", truth="graph", tpcreco=None),
    "geant190_test": dict(desc="190 mbar Geant4 gun MC in the CNN conditions (g190), test split, no noise",
                          graphs=["graphs_g190/g_*_0.pkl"], geom="190", split="test", truth="graph", tpcreco=None),
    "cnnref190": dict(desc="CNN reference sample resources/TPCReco_MC_final_sample.root (190 mbar, 889 events) + its TPCReco",
                      graphs=["infer/cnnref_final.pkl"], geom="190", split=None, truth="cnnref", tpcreco="cnnref"),
    "toy130_E9.78": dict(desc="130 mbar toy MC, Eγ 9.78 MeV, 'best' electronics, 4000 events + makeTrackTree TPCReco",
                         graphs=["infer/mc_[0-3].pkl"], geom="130", split=None, truth="E9.78", tpcreco="E9.78"),
    "data130": dict(desc="real data, run 2022-08-22T22:03 (130 mbar, 9.85 MeV), α+C candidates + TPCReco",
                    graphs=["infer/data_[0-9].pkl"], geom="130", split=None, truth=None, tpcreco="data"),
}


def _meta(ds):
    m = dict(PRESETS[ds]) if isinstance(ds, str) else dict(ds)
    m.setdefault("name", ds if isinstance(ds, str) else "custom"); m.setdefault("split", None)
    m.setdefault("truth", None); m.setdefault("tpcreco", None); m.setdefault("geom", "130"); m.setdefault("desc", "")
    return m


def load_graphs(ds, max_events=None):
    m = _meta(ds)
    if "images" in m:              # build graphs from an image file (cached)
        out = f"{B}/infer/custom_{os.path.splitext(os.path.basename(m['images']))[0]}.pkl"
        if not os.path.exists(out):
            os.makedirs(os.path.dirname(out), exist_ok=True)
            env = dict(os.environ, ELITPC_GEOM=m["geom"], NPROC=os.environ.get("NPROC", "4"))
            subprocess.run([sys.executable, f"{SCRIPTS}/build_infer.py", "npy:" + os.path.abspath(m["images"]), "0", out], env=env, check=True)
        m["graphs"] = [out]
    import gnn_model as gm
    G = []
    for pat in m["graphs"]:
        for f in sorted(glob.glob(pat if os.path.isabs(pat) else f"{B}/{pat}")):
            for g in pickle.load(open(f, "rb")):
                if m["split"] and gm.split_of(g["src"][0], g["src"][1]) != m["split"]:
                    continue
                G.append(g)
            if max_events and len(G) >= max_events:
                break
    return G[:max_events] if max_events else G, m


def _inside(P, geom, m=3.0):
    """inside the readout area and drift range with a margin m [mm] (same definition as sp_study.inside)."""
    G = np.load(geometry(geom))
    POS, PV, ZC = G["strip_pos"], G["pitch_vec"], G["z_of_cell"]
    ok = np.abs(P[..., 2]) < -ZC[0] - m
    for d in range(3):
        u = P[..., :2] @ PV[d]
        ok &= (u > np.nanmin(POS[d]) + m) & (u < np.nanmax(POS[d]) - m)
    return ok


def truth_and_reco(m, P):
    """arrays aligned with the prediction rows P: t_vtx / t_aend / t_cend, rt (1 = 16O(g,a)12C), cont (contained),
    and r_vtx / r_aend / r_cend (TPCReco, NaN where it has no alpha + 12C result) when available;
    data: keep (event passes the data cleaning, quality/clean_data.npz)."""
    N = len(P["skip"]); nan = lambda: np.full((N, 3), np.nan)
    T = dict(t_vtx=nan(), t_aend=nan(), t_cend=nan(), rt=np.zeros(N, int), cont=np.zeros(N, bool),
             r_vtx=nan(), r_aend=nan(), r_cend=nan(), has_truth=m["truth"] is not None, has_reco=m["tpcreco"] is not None)
    src = P["src"]
    if m["truth"] == "graph":
        T.update(t_vtx=P["t_vtx"], t_aend=P["t_aend"], t_cend=P["t_cend"], rt=P["rt"], cont=P["contained"])
    if "cnnref" in (m["truth"], m["tpcreco"]):
        F = np.load(f"{B}/cnnref/final_truth.npz"); i = np.array([s[2] for s in src]); r = np.arange(len(F["eventId"]))
        ia, ic = np.argmax(F["sim_pid"] == 1, 1), np.argmax(F["sim_pid"] == 2, 1)
        if m["truth"] == "cnnref":
            T["t_vtx"], T["t_aend"], T["t_cend"] = F["sim_start"][r, ia][i], F["sim_end"][r, ia][i], F["sim_end"][r, ic][i]
            T["rt"][:] = 1; T["cont"] = _inside(T["t_aend"], "190") & _inside(T["t_cend"], "190")
        if m["tpcreco"] == "cnnref":
            ok = ((F["reco_pid"] == 1).any(1) & (F["reco_pid"] == 2).any(1))[i]
            ra, rc = np.argmax(F["reco_pid"] == 1, 1), np.argmax(F["reco_pid"] == 2, 1)
            for k, v in (("r_vtx", F["reco_start"][r, ra]), ("r_aend", F["reco_end"][r, ra]), ("r_cend", F["reco_end"][r, rc])):
                T[k] = np.where(ok[:, None], v[i], np.nan)
    if "E9.78" in (m["truth"], m["tpcreco"]):
        from use_reco_analysis import load as load_tt
        for c in sorted({int(s[1]) for s in src}):
            rows = np.array([j for j, s in enumerate(src) if int(s[1]) == c]); i = np.array([int(src[j][2]) for j in rows])
            t = np.load(f"{CR}/mcdata/mc/E9.78_c{c}_truth.npz")
            T["t_vtx"][rows], T["t_aend"][rows], T["t_cend"][rows] = t["vtx"][i], t["a_stop"][i], t["c_stop"][i]
            T["rt"][rows] = t["rt"][i]
            T["cont"][rows] = _inside(t["vtx"][i], "130") & _inside(t["a_stop"][i], "130") & _inside(t["c_stop"][i], "130")
            R = load_tt(f"{CR}/mcdata/reco/E9.78_c{c}_best/TrackTree_E9.78_c{c}_best.root"); _reco_rows(T, R, rows, i, ZSHIFT["130"], True)
    if m["tpcreco"] == "data":
        for k in sorted({int(s[1]) for s in src}):
            rows = np.array([j for j, s in enumerate(src) if int(s[1]) == k]); i = np.array([int(src[j][2]) for j in rows])
            _reco_rows(T, dict(np.load(f"{CR}/mcdata/data/rows_{k}.npz")), rows, i, ZSHIFT["130"], False)
        C = np.load(f"{B}/quality/clean_data.npz")        # data cleaning (keep_eval): clean alpha + 12C candidates
        keep = {(int(f), int(e)): bool(v) for f, e, v in zip(C["fidx"], C["i"], C["keep_eval"])}
        T["keep"] = np.array([keep.get((int(s[1]), int(s[2])), False) for s in src])
    return T


def _reco_rows(T, R, rows, i, zsh, by_event_id):
    """TPCReco alpha + 12C result (eventType 3) of events i into prediction rows. TrackTree (MC): rows matched by
    eventId; data rows_k.npz: row index = event index in img_k."""
    ok = np.asarray(R["eventType"]) == 3
    if by_event_id:
        pos = {int(e): j for j, e in enumerate(np.asarray(R["eventId"]))}
        j = np.array([pos.get(int(e), -1) for e in i])
    else:
        j = np.asarray(i)
    good = (j >= 0) & ok[np.clip(j, 0, None)]
    for k, p in (("r_vtx", "Vtx"), ("r_aend", "AlphaEnd"), ("r_cend", "CarbonEnd")):
        v = np.stack([np.asarray(R["x" + p]), np.asarray(R["y" + p]), np.asarray(R["z" + p]) - zsh], 1)
        out = np.full((len(rows), 3), np.nan); out[good] = v[j[good]]
        T[k][rows] = out


_IMG_CACHE = {}
KOFF_PREFIX = {0: "tc", 100: "tg", 200: "g190", 300: "tgg"}     # build_graphs.py file-id offsets


def image_of(src):
    """raw image (3, 256, 512) [plane, strip, time cell] (ADC, sections summed) of the event with graph src."""
    a, b, c = src
    if isinstance(a, str):
        if a == "data":
            path, i = f"{CR}/mcdata/data/img_{int(b)}.npy", int(c)
        elif a == "mc":
            path, i = f"{CR}/mcdata/dig/PEventTPC_E9.78_c{int(b)}_best_img.npy", int(c)
        elif a.startswith("dig:"):
            path, i = f"{CR}/mcdata/dig/PEventTPC_{a[4:]}_img.npy", int(c)
        elif a.startswith("npy:"):
            path, i = (a[4:] if a[4:].startswith("/") else f"{B}/{a[4:]}"), int(c)
        else:
            raise ValueError(f"unknown source {src}")
    else:                                    # labelled MC graph: (file id = offset + k, event, noise variant)
        off = max(o for o in KOFF_PREFIX if o <= int(a))
        path, i = f"{B}/lab/{KOFF_PREFIX[off]}_{int(a) - off}_img.npy", int(b)
        ex = os.path.join(REPO, "examples", "g190_test20_images.npz")
        if not os.path.exists(path) and int(a) == 200 and os.path.exists(ex):     # example events (examples/)
            evs = list(np.load(ex)["event"])
            if i not in evs:
                raise FileNotFoundError(f"{path} is not here; examples/ holds the images of events {evs} only")
            path, i = ex, evs.index(i)
    if path not in _IMG_CACHE:
        _IMG_CACHE[path] = np.load(path)["images"] if path.endswith(".npz") else np.load(path, mmap_mode="r")
    return np.asarray(_IMG_CACHE[path][i], dtype=np.float32)
