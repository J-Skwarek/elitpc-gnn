"""Build notebooks/GNN_predict_resolution.ipynb and notebooks/GNN_model_and_training.ipynb.

The training notebook shows the model / feature / loss code inline: it is taken with inspect.getsource from
scripts/gnn_model.py, so the notebook and the module (used for inference) can not drift apart.
"""
import inspect, os, sys, nbformat as nbf
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import REPO as B        # the notebooks are written to REPO/notebooks
import gnn_model as gm
from nb_guide import GUIDE
os.makedirs(f"{B}/notebooks", exist_ok=True)
WHICH = sys.argv[1] if len(sys.argv) > 1 else "all"     # all | predict | train | display (only the chosen notebook is rewritten)
KS = {"kernelspec": {"display_name": "Python 3 (ipykernel)", "language": "python", "name": "python3"}}


def new():
    C = []
    return C, (lambda s: C.append(nbf.v4.new_markdown_cell(s))), (lambda s: C.append(nbf.v4.new_code_cell(s)))


SETUP = """import sys, os, time, importlib
import numpy as np, pandas as pd, torch
import matplotlib.pyplot as plt
from IPython.display import display
import warnings; warnings.filterwarnings("ignore", category=UserWarning)   # matplotlib marker warnings

from pathlib import Path
REPO = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "scripts" / "paths.py").exists())   # the repository
sys.path.insert(0, str(REPO / "scripts"))
from paths import WORK as ML, RUNS, TPCRECO_PYTHON   # ML: working area with graphs_*/, infer/ (see scripts/paths.py)
sys.path.append(TPCRECO_PYTHON)                       # TPCReco PythonAnalysis/python: plotting_functions, utility_functions
"""

# ====================================================================================== prediction notebook
C, md, code = new()
md("""# GNN: predictions and resolution plots

Loads a trained ELITPC GNN, runs it on a dataset of your choice and makes the resolution plots of the existing ML
notebooks (`ELITPC_analysis_ML.ipynb`, `WAWTPC_ML.ipynb`) with the same `plotting_functions`:
`plotEndPointRes` (XYZ and UVWT), `plotLengthPull`, `plotLengthPullEvolution`, `plotOpeningAngleCos`,
`plotEffMaps`, `controlPlots`.
When the dataset has a TPCReco result for the same events, each plot is also made for TPCReco.

**What to change:** the configuration cell below (model `RUN` / `CKPT`, `DATASET`, optional cuts).
- Models are in `ml_gnn/runs/<RUN>/` (`best.pt` = checkpoint chosen on validation vertex + α-end error):
  - `v1_geant`: 130 mbar, trained on Geant4 MC (main model)
  - `v1_toy`: 130 mbar, trained on toy MC
  - `g190`: 190 mbar, conditions of the CNN gun sample
  - `v0_mirror`: first model, toy MC at a single Eγ (memorises the kinematics, see README)
- Datasets: the presets in `scripts/gnn_datasets.py` (listed by the next cell), or your own image file:
  `DATASET = dict(images="/path/to/images.npy", geom="130")`, an (N, 3, 256, 512) array of raw ADC per
  (plane U/V/W, strip, time cell), sections summed. The graphs are built once and cached.
- Match the model to the pressure: 130 mbar models on `geom="130"` datasets, `g190` on `geom="190"`.

**Conventions** (as in the original notebooks):
- residuals are RECO − GEN;
- "_sim" is the MC truth, "_reco" is the GNN or TPCReco;
- coordinates are in mm, in the detector frame (z = drift axis, with the trigger-shifted MC vertex);
- only ¹⁶O(γ,α)¹²C events with all three points contained are used for the resolution plots.

Kernel: `python3`. It has torch with CUDA, plus tensorflow for `plotting_functions`.""")
md(GUIDE)
code(SETUP + """import gnn_model as gm, gnn_datasets as gd, event_display as ED
import plotting_functions as plf, utility_functions as utils

params = {'legend.fontsize': 'xx-large', 'figure.figsize': (10, 7), 'axes.labelsize': 'xx-large',
          'axes.titlesize': 'xx-large', 'xtick.labelsize': 'xx-large', 'ytick.labelsize': 'xx-large'}
plt.rcParams.update(params)
pd.DataFrame({k: [v["geom"], v["desc"]] for k, v in gd.PRESETS.items()}, index=["geom", "description"]).T""")

md("## Configuration")
code("""RUN = "v1_geant"              # model: runs/<RUN>/
CKPT = "best"                 # best | last
DATASET = "geant130_test"     # preset name (table above) or dict(images="....npy", geom="130")
MAX_EVENTS = None             # e.g. 2000 for a quick look
ALPHA_LENGTH_CUT = None       # e.g. (30, 100): alpha length window in mm (the CNN training selection)
ESTIMATOR = "A"               # event estimator from the per-spacepoint outputs (gm.predict):
                              #  "A"  local weighting + densest mode of the spacepoint votes + 12C fallback (default;
                              #       docs/STUDY_LOG.md section 9 (repo; README.md here): vertex 0.19 -> 0.11 mm, alpha-length sigma 0.74 -> 0.48 mm
                              #       on Geant4 MC, data disagreement with TPCReco 11.6 % -> 3.7 %), ~30 s per 2.5k events on CPU
                              #  "E0" weighted mean, as used in training/validation
DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"

name = DATASET if isinstance(DATASET, str) else os.path.basename(DATASET.get("images", "custom")).replace(".npy", "")
OUT = f"{ML}/notebooks/output/{RUN}_{name}"            # plotting_functions save to ./fig_png/
os.makedirs(f"{OUT}/gnn/fig_png", exist_ok=True); os.makedirs(f"{OUT}/tpcreco/fig_png", exist_ok=True)
def figdir(algo):
    os.chdir(f"{OUT}/{algo}")""")

md("## Load the dataset and the model, make predictions")
code("""t0 = time.time()
G, meta = gd.load_graphs(DATASET, MAX_EVENTS)
print(f"{meta['name']}: {meta['desc']}")
print(f"{len(G)} events ({sum(bool(g.get('skip', False)) for g in G)} fail the graph cuts: < 50 spacepoints or < 6 hits in a plane), "
      f"loaded in {time.time() - t0:.0f} s")

model, args = gm.load_model(RUN, CKPT, DEVICE)
print(f"model {RUN}/{CKPT}.pt: {sum(p.numel() for p in model.parameters()):,} parameters, trained on {args['graphs']}")
t0 = time.time()
P = gm.predict(model, G, hits=True, estimator=ESTIMATOR)
print(f"predicted {len(G)} events in {time.time() - t0:.1f} s (estimator {ESTIMATOR})")
T = gd.truth_and_reco(meta, P)
print("truth:", meta["truth"], "| TPCReco:", meta["tpcreco"])""")

md("""### Event selection and DataFrames
Same column layout as the original notebooks: `xVtx_sim`, `xVtx_reco`, `xAlpha_sim`, ... (`utils.columns_XYZ`; `utils.columnsXYZ` in older TPCReco).
Events with a failed reconstruction are excluded from the resolution plots and counted in the efficiency. A GNN
result needs all three points; when no spacepoint is classified ¹²C, the ¹²C end is NaN ("no 12C found").
On real data that is expected for ¹²C(γ,α)⁸Be events.""")
code("""ok_g = ~P["skip"] & np.isfinite(P["vtx"][:, 0]) & np.isfinite(P["aend"][:, 0]) & np.isfinite(P["cend"][:, 0])
no_c = ~P["skip"] & np.isfinite(P["vtx"][:, 0]) & ~np.isfinite(P["cend"][:, 0])     # GNN found no 12C track
ok_r = np.isfinite(T["r_vtx"][:, 0])
if T["has_truth"]:
    base = (T["rt"] == 1) & T["cont"]                         # contained 16O(g,a)12C events
    Lt = np.linalg.norm(T["t_aend"] - T["t_vtx"], axis=1)
    if ALPHA_LENGTH_CUT:
        base &= (Lt > ALPHA_LENGTH_CUT[0]) & (Lt < ALPHA_LENGTH_CUT[1])
else:
    base = T.get("keep", np.ones(len(ok_g), bool))             # data: cleaned alpha + 12C candidates
sel_g = base & ok_g
sel_r = base & ok_r
both = sel_g & sel_r if T["has_reco"] else sel_g
print(f"selected events: {base.sum()}; GNN result: {sel_g.sum()} ({sel_g.sum() / max(base.sum(), 1):.1%}, "
      f"no 12C found: {(base & no_c).sum()})", end="")
print(f"; TPCReco alpha+12C result: {sel_r.sum()} ({sel_r.sum() / max(base.sum(), 1):.1%}); both: {both.sum()}" if T["has_reco"] else "")

cols = (utils.columns_XYZ if hasattr(utils, "columns_XYZ") else utils.columnsXYZ)
def to_df(sel, algo):
    \"\"\"algo 'g' = GNN, 'r' = TPCReco; truth columns are NaN for data.\"\"\"
    reco = {"Vtx": P["vtx"], "Alpha": P["aend"], "Carbon": P["cend"]} if algo == "g" else \\
           {"Vtx": T["r_vtx"], "Alpha": T["r_aend"], "Carbon": T["r_cend"]}
    sim = {"Vtx": T["t_vtx"], "Alpha": T["t_aend"], "Carbon": T["t_cend"]}
    d = {}
    for c in cols:
        j, part = "xyz".index(c[0]), c[1:]
        d[c + "_sim"] = sim[part][sel, j]; d[c + "_reco"] = reco[part][sel, j]
    return pd.DataFrame(d).astype("float64")

# resolution plots: events reconstructed by both algorithms when TPCReco is available (same events in both columns)
df_gnn = to_df(both, "g")
df_tpc = to_df(both, "r") if T["has_reco"] else None
df_gnn.describe().T[["count", "mean", "std", "min", "max"]]""")

md("""### Event display
UVW projections of a few selected events. Hit colours are the GNN hit classes (noise / α / ¹²C / α from ⁸Be);
the markers are the endpoints (vertex, α end, ¹²C end).""")
code("""H = {k: v for k, v in P.items() if k.startswith("h_")}
rows = np.where(both)[0][:3]
pts = []
for r in rows:
    p = {"GNN": ("x", "m", [P["vtx"][r], P["aend"][r], P["cend"][r]])}
    if T["has_truth"]: p["truth"] = ("o", "k", [T["t_vtx"][r], T["t_aend"][r], T["t_cend"][r]])
    if T["has_reco"]: p["TPCReco"] = ("+", "tab:orange", [T["r_vtx"][r], T["r_aend"][r], T["r_cend"][r]])
    pts.append(p)
ED.show(H, list(rows), pts, f"{OUT}/event_display.png", f"{RUN} on {name}")
from IPython.display import Image
display(Image(f"{OUT}/event_display.png"))""")

md("## Truth control plots (MC only)")
code("""if T["has_truth"]:
    figdir("gnn"); plf.controlPlots(df_gnn); plt.show()
else:
    print("no truth for this dataset")""")

md("## Resolution plots in XYZ — GNN")
code("""if T["has_truth"]:
    figdir("gnn")
    for edge in ("Vtx", "Alpha", "Carbon"):
        plf.plotEndPointRes(df=df_gnn, edge=edge, coordinates=["x", "y", "z"])
    plf.plotLengthPull(df_gnn, partName="Alpha")
    plf.plotLengthPull(df_gnn, partName="Carbon")
    plf.plotLengthPullEvolution(df_gnn)
    plf.plotOpeningAngleCos(df_gnn)
    plt.show()""")

md("## Resolution plots in XYZ — TPCReco (same events)")
code("""if T["has_truth"] and T["has_reco"]:
    figdir("tpcreco")
    for edge in ("Vtx", "Alpha", "Carbon"):
        plf.plotEndPointRes(df=df_tpc, edge=edge, coordinates=["x", "y", "z"])
    plf.plotLengthPull(df_tpc, partName="Alpha")
    plf.plotLengthPull(df_tpc, partName="Carbon")
    plf.plotLengthPullEvolution(df_tpc)
    plf.plotOpeningAngleCos(df_tpc)
    plt.show()
else:
    print("no truth for this dataset" if not T["has_truth"] else "no TPCReco result for this dataset")""")

md("""## Resolution plots in UVWT
Strip units for u, v, w; time cells for t: the units of `WAWTPC_ML_UVWT.ipynb`.
`utils.XYZtoUVWT_single` hard-codes the 190 mbar drift velocity (6.46 mm/µs). This copy takes the drift velocity
of the dataset geometry (`gd.VDRIFT`: 5.0 mm/µs at 130 mbar / 1764 V) and is otherwise identical.""")
code("""def XYZtoUVWT(data, vdrift):
    referencePoint = np.array([-138.9971, 98.25]); phi = np.pi / 6.0; stripPitch = 1.5
    f = 1.0 / 25.0 * vdrift; triggerDelay = 5
    u = -(data[:, 1] - 99.75)
    v = (data[:, 0] - referencePoint[0]) * np.cos(phi) - (data[:, 1] - referencePoint[1]) * np.sin(phi)
    w = (data[:, 0] - referencePoint[0]) * np.cos(-phi) - (data[:, 1] - referencePoint[1]) * np.sin(-phi) + 98.75
    t = data[:, 2] / f + 256 + triggerDelay
    return np.stack((u / stripPitch, v / stripPitch, w / stripPitch, t), axis=1)

def to_df_uvwt(dfx, vdrift):
    d = {}
    for suf in ("_sim", "_reco"):
        for p in ("Vtx", "Alpha", "Carbon"):
            u = XYZtoUVWT(np.stack([dfx["x" + p + suf], dfx["y" + p + suf], dfx["z" + p + suf]], 1), vdrift)
            for j, c in enumerate("uvwt"):
                d[c + p + suf] = u[:, j]
    return pd.DataFrame(d)

if T["has_truth"]:
    for algo, dfx in (("gnn", df_gnn), ("tpcreco", df_tpc)):
        if dfx is None: continue
        figdir(algo); print(algo); du = to_df_uvwt(dfx, gd.VDRIFT[meta["geom"]])
        for edge in ("Vtx", "Alpha", "Carbon"):
            plf.plotEndPointRes(df=du, edge=edge, coordinates=["u", "v", "w", "t"])
        plt.show()""")

md("""## Efficiency maps vs the azimuthal and polar angles of the α
- **Denominator:** all selected events, including those without a reconstruction.
- **Numerator:** the original notebook's selection pullAlpha / dAlpha_sim < 0.05, which is **one-sided**: any
  too-short α passes. The two-sided |pull| / d < 0.05 is printed below.""")
code("""def eff_df(algo):
    d = to_df(base, algo)
    for p in ("Alpha", "Carbon"):
        ds = np.sqrt(sum((d[c + p + "_sim"] - d[c + "Vtx_sim"]) ** 2 for c in "xyz"))
        dr = np.sqrt(sum((d[c + p + "_reco"] - d[c + "Vtx_reco"]) ** 2 for c in "xyz"))
        d["d" + p + "_sim"], d["d" + p + "_reco"], d["pull" + p] = ds, dr, dr - ds
    return d

if T["has_truth"]:
    for algo, label in (("g", "GNN"), ("r", "TPCReco")):
        if algo == "r" and not T["has_reco"]: continue
        figdir("gnn" if algo == "g" else "tpcreco")
        d = eff_df(algo); den = pd.Series(True, index=d.index)
        num = (d["pullAlpha"] / d["dAlpha_sim"] < 0.05)          # NaN (no reconstruction) -> False
        plf.plotEffMaps(d, num, den); plt.suptitle(label); plt.savefig("fig_png/eff_maps.png", bbox_inches="tight"); plt.show()
        two = np.abs(d["pullAlpha"]) / d["dAlpha_sim"] < 0.05
        print(f"{label}: efficiency one-sided {num.mean():.3f}, two-sided {two.mean():.3f}, |pull| < 1 mm {(np.abs(d['pullAlpha']) < 1).mean():.3f}  (N = {len(d)})")""")

md("""## Summary table
μ and σ are the mean and std of GEN − RECO, as in `plotEndPointRes`, so they are sensitive to tails.
σ_rob = 0.7413 × IQR. The length columns are RECO − GEN.""")
code("""rob = lambda x: 0.7413 * np.subtract(*np.nanpercentile(x, [75, 25]))
def summary(d, name):
    r = {"algo": name, "N": len(d)}
    for p in ("Vtx", "Alpha", "Carbon"):
        for c in "xyz":
            x = d[c + p + "_sim"] - d[c + p + "_reco"]
            r[f"{c}{p} mu"], r[f"{c}{p} sig"], r[f"{c}{p} sig_rob"] = x.mean(), x.std(), rob(x)
        r[f"{p} |d| median"] = np.median(np.sqrt(sum((d[c + p + "_sim"] - d[c + p + "_reco"]) ** 2 for c in "xyz")))
    for p in ("Alpha", "Carbon"):
        ds = np.sqrt(sum((d[c + p + "_sim"] - d[c + "Vtx_sim"]) ** 2 for c in "xyz"))
        dr = np.sqrt(sum((d[c + p + "_reco"] - d[c + "Vtx_reco"]) ** 2 for c in "xyz"))
        r[f"L{p} median"], r[f"L{p} sig_rob"], r[f"L{p} |pull|/d<0.05"] = np.median(dr - ds), rob(dr - ds), np.mean(np.abs(dr - ds) / ds < 0.05)
    return r

if T["has_truth"]:
    rows = [summary(df_gnn, f"GNN {RUN}")] + ([summary(df_tpc, "TPCReco")] if T["has_reco"] else [])
    display(pd.DataFrame(rows).set_index("algo").T.round(3))""")

md("""## Hit classification (labelled MC only)
Confusion matrix of the per-hit classes, charge-weighted, with rows = truth. "noise" = hits without signal from any
track.""")
code("""if meta["truth"] == "graph":
    sel_ev = np.isin(P["h_ev"], np.where(ok_g)[0])
    y, yp = P["h_cls"][sel_ev], P["h_prob"][sel_ev].astype(float).argmax(1); q = np.clip(P["h_q"][sel_ev].astype(float), 0, None)
    M = np.zeros((4, 4))
    np.add.at(M, (y, yp), q)
    M = M / M.sum(1, keepdims=True)
    display(pd.DataFrame(M, index=[f"true {c}" for c in gm.HIT_CLASSES], columns=[f"pred {c}" for c in gm.HIT_CLASSES]).round(3))
else:
    print("no per-hit truth for this dataset")""")

md("""## Without truth (real data): GNN vs TPCReco
- α length vs cos θ_beam (beam along −x) for both algorithms;
- the event-by-event differences.""")
code("""if not T["has_truth"] and T["has_reco"]:
    L = lambda a, b: np.linalg.norm(a - b, axis=1)
    cosb = lambda v, e: (e - v)[:, 0] / L(v, e)
    fig, ax = plt.subplots(1, 3, figsize=(20, 6), layout="tight")
    for name_, v, e in (("TPCReco", T["r_vtx"], T["r_aend"]), (f"GNN {RUN}", P["vtx"], P["aend"])):
        ax[0].plot(cosb(v, e)[both], L(v, e)[both], ".", ms=2, alpha=0.5, label=name_)
    ax[0].set_xlabel(r"cos$\\theta_{beam}$ (α)"); ax[0].set_ylabel("α length [mm]"); ax[0].set_ylim(0, 120); ax[0].legend(markerscale=6)
    dl = (L(P["vtx"], P["aend"]) - L(T["r_vtx"], T["r_aend"]))[both]
    ax[1].hist(dl, np.linspace(-40, 40, 161)); ax[1].set_yscale("log"); ax[1].set_xlabel("α length GNN − TPCReco [mm]")
    ax[2].hist(L(P["vtx"], T["r_vtx"])[both], np.linspace(0, 20, 81)); ax[2].set_yscale("log"); ax[2].set_xlabel("|vertex GNN − TPCReco| [mm]")
    plt.show()
    print(f"{both.sum()} events; α length difference: median {np.median(dl):+.2f} mm, |diff| > 5 mm: {np.mean(np.abs(dl) > 5):.1%}")
    print("Truth-free resolution checks (Eγ from the α, p_T balance, beam spot): scripts/data_checks.py")""")

md("""## Saving predictions
`P` (per-event GNN output) and `T` (truth / TPCReco) can be saved for later analysis.""")
code("""# np.savez(f"{OUT}/predictions.npz", **{k: v for k, v in P.items() if k not in ("src", "t_stops", "t_pid")}, src=np.array([list(map(str, s)) for s in P["src"]]))
os.chdir(REPO / "notebooks")""")

nb = nbf.v4.new_notebook(); nb["cells"] = C; nb["metadata"] = KS
if WHICH in ("all", "predict"):
    nbf.write(nb, f"{B}/notebooks/GNN_predict_resolution.ipynb")

# ====================================================================================== training notebook
C, md, code = new()
src = lambda f: inspect.getsource(f).rstrip()
md("""# GNN: model definition and training

The ELITPC GNN, from the input graph to a trained model.
- The code cells are the **same code** as `scripts/gnn_model.py` (the inference module; the notebook builder copies
  it with `inspect.getsource`) and `scripts/train_gnn.py` (the training script used for the models in `runs/`).
- Weights trained here are saved in the same format, so `GNN_predict_resolution.ipynb` can load them
  (`RUN = RUN_NAME`).

By default the notebook runs a **short demo**: 20k events and 12 epochs, about 8 minutes on one L40S (vertex error of a few mm; the full 40-epoch training on 75k events reaches 0.25 mm).
The full trainings were run from the shell; the commands are at the end.

### Overview
1. **Input graph per event** (`scripts/build_graphs.py`):
   - Image: raw ADC per (plane U/V/W, strip, time cell) → common-mode subtraction → deconvolution of the 232 ns
     AGET response → threshold 4.5 σ_noise → **hits**: (plane, strip, time) pixels merged into 1 mm time bins.
   - **Spacepoints (SPs):** U/V/W hit triplets that meet in 3D (Σu ≈ 0, same time bin). The charge is shared
     between candidate SPs with a non-negative least-squares solve. Many SPs are **ghosts** (wrong combinations).
   - **Edges:** a Delaunay graph between hits of the same plane (in the (strip, time) plane), and each SP
     connects to its three hits.
2. **Network** (NuGraph2-like): hit nodes and SP nodes. Each of 5 iterations passes messages hit↔hit within a
   plane, then hits → SP, then SP → hits.
3. **Heads and losses:**
   - per-hit class: noise / α / ¹²C / α from ⁸Be (cross-entropy);
   - per-SP real-vs-ghost (binary cross-entropy);
   - class of real SPs (cross-entropy);
   - per real SP, the 3D offsets to the vertex and to the end of its own track (smooth L1).
4. **Event output:**
   - vertex = weighted mean of (SP + predicted vertex offset) over SPs, weight p_real²;
   - α end / ¹²C end = the same with (p_real · p_class)².
5. **Symmetries:**
   - coordinates are relative to the event's charge centroid (translation invariance);
   - y-mirror augmentation (U → U, V ↔ W), a detector symmetry that keeps the angles to the beam and drift axes;
   - per-plane gain jitter. Several real-noise variants of each MC event are made offline.

### Training data
MC made with `mcRunController` with the `TrackCharge` exporter (the true charge of each generated track before
electronics). Then:
1. `scripts/make_labels.py`: electronics model + real-data noise → images with per-pixel particle labels;
2. `scripts/build_graphs.py`: graphs with per-hit / per-SP labels.

| graph directory | sample | events (× noise variants) |
|---|---|---|
| `graphs_v1g/` | 130 mbar, Geant4, flat Eγ 8.5–11.5 MeV, ¹⁶O and ¹²C(γ,α)⁸Be | 24k × 4 |
| `graphs_v1/` | the same with toy ionisation | 24k × 4 |
| `graphs_g190/` | 190 mbar Geant4 gun MC, CNN conditions | 10k × 1 |""")
code(SETUP + """import json, glob, pickle
import torch.nn as nn, torch.nn.functional as Fn
from gnn_model import split_of, centroid, PV, S, OS, HIT_CLASSES     # small helpers, shown in scripts/gnn_model.py""")

md("## Configuration")
code("""GRAPHS = ["graphs_v1g"]       # graph directories under ml_gnn/ (comma list in train_gnn.py --graphs)
VARIANTS = 1                  # noise variants per event used for training (v1: 4)
MAX_TRAIN = 20000             # demo: number of training graphs (None = all; full v1: 75k)
EPOCHS = 12                   # demo (v1: 40, g190: 60)
HIDDEN, ITERS = 128, 5        # model size: hidden width, message-passing iterations
LR = 1e-3                     # peak learning rate (OneCycle)
EDGE_BUDGET = 400_000         # batch = as many events as fit in this many edges
WORKERS = 3                   # data-loader processes (augmentation + batching on CPU)
SELECT = "pos"                # checkpoint selection on validation: "pos" (vertex + alpha-end median) or "loss"
RUN_NAME = "nb_demo"          # weights -> runs/<RUN_NAME>/{best,last}.pt
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
OUT = f"{RUNS}/{RUN_NAME}"; os.makedirs(OUT, exist_ok=True)
torch.manual_seed(0); np.random.seed(0)""")

md("""## 1. Load the graphs and split them
The split is by event (hash of the file id and the event number): 80 % train (all noise variants), 10 % validation,
10 % test (variant 0 only). The same events are therefore never in two splits, whatever the noise variant.""")
code("""def load(graph_dirs, variants, max_train=None):
    D = {"train": [], "val": [], "test": []}
    files = sorted(f for d in graph_dirs for f in glob.glob(f"{ML}/{d}/g_*_*.pkl"))
    for f in files:
        k, v = (int(x) for x in os.path.basename(f)[2:-4].split("_"))
        if v >= variants:
            continue
        for g in pickle.load(open(f, "rb")):
            s = split_of(g["src"][0], g["src"][1])
            if s == "train" or v == 0:
                D[s].append(g)
        if max_train and len(D["train"]) > max_train:
            break
    return D

t0 = time.time()
D = load(GRAPHS, VARIANTS, MAX_TRAIN)
print({k: len(v) for k, v in D.items()}, f"loaded in {time.time() - t0:.0f} s")""")

md("""### What one graph contains
- `h_*`: hits (plane, strip coordinate u [mm], z [mm], charge, number of pixels; truth class);
- `s_*`: spacepoints (xyz, charge per plane, hit indices, distance to the nearest true energy deposit `s_d`,
  truth track and class);
- `e_pl`: hit–hit edges within a plane;
- `vtx`, `trk_stop`, `trk_pid`, `rt`: event truth (`rt` 1 = ¹⁶O(γ,α)¹²C, 6 = ¹²C(γ,α)⁸Be → 3α).""")
code("""g = D["train"][0]
display(pd.DataFrame([(k, getattr(v, "shape", v), getattr(v, "dtype", type(v).__name__)) for k, v in sorted(g.items())],
                     columns=["key", "shape / value", "dtype"]).set_index("key"))
fig, ax = plt.subplots(1, 4, figsize=(22, 5), layout="tight")
for p in range(3):
    m = g["h_plane"] == p
    ax[p].scatter(g["h_u"][m], g["h_z"][m], c=[["0.6", "tab:red", "tab:blue", "tab:green"][c] for c in g["h_cls"][m]], s=4)
    ax[p].set_title(f"plane {'UVW'[p]}: hits coloured by truth class"); ax[p].set_xlabel("u [mm]"); ax[p].set_ylabel("z [mm]")
real = g["s_d"] < 3
ax[3].scatter(g["s_xyz"][~real, 0], g["s_xyz"][~real, 1], s=2, c="0.7", label="ghost SP")
ax[3].scatter(g["s_xyz"][real, 0], g["s_xyz"][real, 1], s=2, c="k", label="real SP (< 3 mm from a true deposit)")
ax[3].plot(*g["vtx"][:2], "r*", ms=15, label="vertex"); ax[3].legend(fontsize=11); ax[3].set_xlabel("x [mm]"); ax[3].set_ylabel("y [mm]")
plt.show()""")

md("""## 2. Features, targets and augmentation
`featurize` turns a graph into network inputs and targets:
- **hit features (7):** u, z relative to the centroid / 50 mm; log charge; number of pixels; plane one-hot;
- **SP features (8):** xyz relative / 50 mm; log charge per plane (3); log NNLS weight; u-sum residual;
- **edge features (2):** Δu, Δz between the two hits;
- **targets:** hit class, SP real / ghost, SP class, SP offsets to the vertex and its track end (/10 mm).

During training, the y-mirror (p = 0.5) and the gain jitter are applied here.""")
code(src(gm.featurize))
code(src(gm.ncost) + "\n\n\n" + src(gm.batches) + "\n\n\n" + src(gm.collate) + "\n\n\n" + src(gm.to))

md("""## 3. The model
`Conv` is a gated edge-MLP message-passing layer:
- message m_ij = MLP([x_i, x_j, e_ij]) · σ(gate);
- the destination node is updated with a residual MLP on [x_j, mean of its messages].

`Net` has three `Conv` per iteration (in-plane hit–hit, hit → SP, SP → hit) and four output heads.""")
code(src(gm.mlp) + "\n\n\n" + src(gm.Conv) + "\n\n\n" + src(gm.Net))
code("""model = Net(HIDDEN, ITERS).to(DEVICE)
print(model.__class__.__name__, f"{sum(p.numel() for p in model.parameters()):,} parameters")
b = to(collate([featurize(D["train"][j]) for j in range(4)]), DEVICE)
with torch.no_grad():
    out = model(b)
print("outputs for a batch of 4 events:", {n: tuple(o.shape) for n, o in zip(("hit class", "SP real", "SP class", "SP offsets"), out)})""")

md("""## 4. Losses and event-level estimates
The total loss is the plain sum of the four losses. The offsets are trained only on real SPs of contained events.

`event_estimates` (weighted mean of the SP votes) is used for validation during training. At inference,
`gm.predict` uses `gm.estimate_A` by default: local weighting plus the densest mode of the votes plus a ¹²C fallback,
computed from the same network outputs. It halves the vertex error and the α-length spread (`error_analysis/REPORT.md`; study log section 9).""")
code(src(gm.losses) + "\n\n\n" + src(gm.event_estimates))

md("""## 5. Validation metrics
These are computed per epoch on the validation set:
- hit accuracy and ghost AUC;
- median 3D errors of the vertex, α end and ¹²C end (contained events);
- α-length bias and σ_rob.""")
code("""@torch.no_grad()
def evaluate(model, G):
    model.eval()
    tot, n = np.zeros(4), 0
    hy, hp, sy, sp_, V, AE, CE, Tr, CONT, RT = ([] for _ in range(10))
    for bl in batches(G, EDGE_BUDGET, False):
        b = to(collate([featurize(G[j]) for j in bl]), DEVICE)
        with torch.autocast(DEVICE.type, dtype=torch.bfloat16, enabled=DEVICE.type == "cuda"):
            out = model(b)
        tot += np.array([x.item() for x in losses(out, b)]); n += 1
        hy.append(b["hy"].cpu()); hp.append(out[0].float().argmax(1).cpu())
        sy.append(b["sreal"].cpu()); sp_.append(torch.sigmoid(out[1].float()).cpu())
        v, ae, ce = event_estimates(out, b)
        V.append(v.cpu()); AE.append(ae.cpu()); CE.append(ce.cpu()); Tr.append(b["ev"].cpu()); CONT.append(b["cont"].cpu().numpy()); RT.append(b["rt"].cpu().numpy())
    hy, hp, sy, sp_ = (torch.cat(x).numpy() for x in (hy, hp, sy, sp_))
    V, AE, CE, Tr = (torch.cat(x).numpy() for x in (V, AE, CE, Tr)); CONT, RT = np.concatenate(CONT), np.concatenate(RT)
    m = CONT.astype(bool); o = m & (RT == 1)
    dv = np.linalg.norm(V - Tr[:, 0:3], axis=1)[m]; da = np.linalg.norm(AE - Tr[:, 3:6], axis=1)[m]
    dc = np.linalg.norm(CE - Tr[:, 6:9], axis=1)[o]
    dl = (np.linalg.norm(AE - V, axis=1) - np.linalg.norm(Tr[:, 3:6] - Tr[:, 0:3], axis=1))[m]
    from sklearn.metrics import roc_auc_score
    rob = lambda x: 0.7413 * np.subtract(*np.percentile(x, [75, 25]))
    return dict(loss=(tot / max(n, 1)).tolist(), hit_acc=float((hy == hp).mean()), ghost_auc=float(roc_auc_score(sy > 0.5, sp_)),
                vtx_med=float(np.median(dv)), aend_med=float(np.median(da)), cend_med=float(np.median(dc)) if len(dc) else np.nan,
                alen_bias=float(np.median(dl)), alen_res=float(rob(dl)))""")

md("""## 6. Training
- AdamW (weight decay 1e-4) with a one-cycle learning-rate schedule (5 % warm-up);
- bfloat16 autocast and gradient clipping at 1;
- batches packed by edge count, built in `WORKERS` background processes;
- after every epoch the model is evaluated on the validation set. `best.pt` is the epoch with the lowest
  vertex + α-end median error (`SELECT = "pos"`), and `last.pt` is the last epoch.""")
code("""model = Net(HIDDEN, ITERS).to(DEVICE)
opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
nb = len(batches(D["train"], EDGE_BUDGET, True))
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=EPOCHS * nb + 10, pct_start=0.05)
json.dump(dict(name=RUN_NAME, hidden=HIDDEN, iters=ITERS, epochs=EPOCHS, lr=LR, mirror=1, gain=1, variants=VARIANTS,
               edge_budget=EDGE_BUDGET, graphs=",".join(GRAPHS), select=SELECT, max_train=MAX_TRAIN), open(f"{OUT}/args.json", "w"))

class TrainSet(torch.utils.data.Dataset):          # featurize with augmentation, in the loader processes
    def __init__(s, G): s.G = G
    def __len__(s): return len(s.G)
    def __getitem__(s, j): return featurize(s.G[j], train=True)
ds = TrainSet(D["train"])

history, best = [], np.inf
for ep in range(EPOCHS):
    model.train(); t0 = time.time(); tl, nbt = np.zeros(4), 0
    dl = torch.utils.data.DataLoader(batches(D["train"], EDGE_BUDGET, True), batch_size=None, shuffle=False,
                                     num_workers=WORKERS, collate_fn=lambda idx: collate([ds[j] for j in idx]))
    for b in dl:
        b = to(b, DEVICE)
        with torch.autocast(DEVICE.type, dtype=torch.bfloat16, enabled=DEVICE.type == "cuda"):
            out = model(b)
        L = losses(out, b); loss = sum(L)
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if sched.last_epoch < sched.total_steps - 1:
            sched.step()
        tl += np.array([x.item() for x in L]); nbt += 1
    r = evaluate(model, D["val"]); r.update(epoch=ep, train_loss=(tl / nbt).tolist(), time=time.time() - t0)
    history.append(r)
    print(f"ep {ep:3d} {r['time']:.0f}s train {sum(r['train_loss']):.3f} val {sum(r['loss']):.3f} hit {r['hit_acc']:.3f} "
          f"ghostAUC {r['ghost_auc']:.3f} vtx {r['vtx_med']:.2f} aend {r['aend_med']:.2f} alen {r['alen_bias']:+.2f}/{r['alen_res']:.2f} cend {r['cend_med']:.2f}")
    score = sum(r["loss"]) if SELECT == "loss" else r["vtx_med"] + r["aend_med"]
    if score < best:
        best = score; torch.save(model.state_dict(), f"{OUT}/best.pt")
    torch.save(model.state_dict(), f"{OUT}/last.pt")
with open(f"{OUT}/log.jsonl", "w") as f:
    for r in history: f.write(json.dumps(r) + "\\n")""")

md("""## 7. Training history
For comparison, the full-size logs of the trained models (`runs/<run>/log.jsonl`) are plotted with the demo.""")
code("""def plot_history(logs):
    fig, ax = plt.subplots(1, 3, figsize=(20, 5), layout="tight")
    for name_, H in logs.items():
        ep = [r["epoch"] for r in H]
        ax[0].plot(ep, [sum(r["train_loss"]) for r in H], "--", label=f"{name_} train")
        ax[0].plot(ep, [sum(r["loss"]) for r in H], "-", label=f"{name_} val")
        ax[1].plot(ep, [r["vtx_med"] for r in H], label=name_); ax[2].plot(ep, [r["aend_med"] for r in H], label=name_)
    ax[0].set_ylabel("loss (sum of 4)"); ax[0].set_yscale("log")
    ax[1].set_ylabel("vertex median error [mm]"); ax[2].set_ylabel("α end median error [mm]")
    for a in ax: a.set_xlabel("epoch"); a.legend(fontsize=11)
    ax[1].set_yscale("log"); ax[2].set_yscale("log")
    plt.show()

logs = {RUN_NAME: history}
for run in ("v1_geant", "v1_toy"):
    f = f"{RUNS}/{run}/log.jsonl"
    if os.path.exists(f):
        logs[run] = [json.loads(l) for l in open(f)]
plot_history(logs)""")

md("## 8. Test-set evaluation of the best checkpoint")
code("""model.load_state_dict(torch.load(f"{OUT}/best.pt", weights_only=True))
r = evaluate(model, D["test"])
print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}))
print(f"The weights are in {OUT}/; use them in GNN_predict_resolution.ipynb with RUN = '{RUN_NAME}'.")""")

md("""## Full-size training (shell)
The models in `runs/` were trained with `scripts/train_gnn.py`. It is the same code as above, plus a few
command-line options.
Each run needs about 5 GB of GPU memory and takes about 2.5 min per epoch for 75k graphs on an L40S. The CPU limit
on this server is 8 cores, so use `--workers 3` per run when two run at once.
```
cd <repository>          # set ELITPC_GNN_WORK to the directory with graphs_*/ (scripts/paths.py)
python3 scripts/train_gnn.py --name v1_geant --gpu 0 --graphs graphs_v1g --variants 4 --select pos --epochs 40 --workers 3
python3 scripts/train_gnn.py --name v1_toy   --gpu 1 --graphs graphs_v1  --variants 4 --select pos --epochs 40 --workers 3
ELITPC_GEOM=190 python3 scripts/train_gnn.py --name g190 --gpu 1 --graphs graphs_g190 --variants 1 --select pos --epochs 60 --workers 2
```
Outputs: `runs/<name>/{args.json, log.jsonl, best.pt, last.pt, test.json}`.

New training data:
1. MC with `mcRunController`, with the `TrackCharge` exporter on (configs in `mc_v1g/`, `mc_g190/`; script
   `scripts/gen_mc_v1g.sh`);
2. `scripts/make_labels.py`: electronics + noise, per-pixel labels;
3. `scripts/build_graphs.py <file> <variant> <out.pkl> <prefix>`.

`scripts/pipeline_v1g.sh` runs steps 2–3 for one file. With 32 GB of memory, run at most 3 `make_labels.py` at once.""")
code("""os.chdir(REPO / "notebooks")""")

nb = nbf.v4.new_notebook(); nb["cells"] = C; nb["metadata"] = KS
if WHICH in ("all", "train"):
    nbf.write(nb, f"{B}/notebooks/GNN_model_and_training.ipynb")
# ====================================================================================== event display notebook
C, md, code = new()
md("""# GNN event display, TPCReco style

Raw charge of each U/V/W projection, strip vs time cell, as in the TPCReco GUI: ROOT kBird palette, bins below `THR_SIGMA` σ of
the noise left white (`THR_SIGMA`, default 5; 0 = every positive bin as in ROOT colz). The overlays are:
- **GNN** (magenta): vertex ★, α end ●, ¹²C end ○. Lines run from the vertex to the α end (solid) and to the ¹²C
  end (dashed). The title gives the GNN reaction call: the charge share of real spacepoints classified
  α / ¹²C / α-from-⁸Be; "⁸Be-like" if the ⁸Be-α share is ≥ 0.2. A ⁸Be-like event (¹²C(γ,α)⁸Be → 3 α) has no ¹²C
  end; instead the ends of the two α from the ⁸Be breakup are drawn (dotted lines, ◆; `gm.be_ends`, from the same
  network outputs). On data about half of the clean α+C candidates are ⁸Be-like.
- **TPCReco** fits in these files are always the 2-prong α + ¹²C hypothesis, also for 3-α events: there its "¹²C"
  covers the two ⁸Be α.
- **MC truth** draws all true tracks (3 for ⁸Be events).
- **TPCReco** (black, squares), when the dataset has it.
- **MC truth** (red, ×), for MC.

The points are projected with the strip geometry. The GNN and truth are in the drift frame without the electronics
delay, so they are drawn 7.7 time cells later, where the raw AGET signal is.

**What to change:** the configuration cell (`RUN`, `DATASET`, `ESTIMATOR`, which events). The figures are also saved
to `notebooks/output/event_display/<RUN>_<dataset>/`.""")
md(GUIDE)
code(SETUP + """import gnn_model as gm, gnn_datasets as gd, event_display_tpc as EDT
from IPython.display import Image""")
md("## Configuration")
code("""RUN = "v1_geant"              # model (runs/<RUN>/); g190 for the 190 mbar datasets
CKPT = "best"
DATASET = "data130"           # preset (gd.PRESETS) or dict(images="....npy", geom="130")
ESTIMATOR = "A"               # "A" (default, improved) or "E0" (as trained)
MAX_EVENTS = 600              # events read from the dataset (the selection is made among them)
N_SHOW = 4                    # events per selection
SELECTIONS = ["16O", "8Be", "disagree", "flip"]
#   random    any event with a GNN result
#   16O / 8Be the GNN calls the event 16O(g,a)12C (alpha + 12C) / 12C(g,a)8Be (3 alpha)
#   disagree  GNN and TPCReco alpha length differ by > 5 mm (needs TPCReco)
#   flip      GNN alpha direction opposite to TPCReco's (needs TPCReco)
#   no12C     16O-like call but no 12C end found
#   worst     largest GNN alpha-length error vs truth (MC only)
#   [i, j, ...] explicit row numbers of the dataset
ZOOM = True
THR_SIGMA = 5.0               # bins below THR_SIGMA x noise RMS are white; 0 = all positive bins (ROOT colz style).
                              # Below ~5: the slow tail of the AGET pulse (1-2 % of the peak, 50-80 cells long) shows up
                              # as horizontal bars on strips next to the track (real data, not a display artefact)
SEED = 1
DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"
name = DATASET if isinstance(DATASET, str) else os.path.basename(DATASET.get("images", "custom")).replace(".npy", "")
OUT = f"{ML}/notebooks/output/event_display/{RUN}_{name}"; os.makedirs(OUT, exist_ok=True)""")
md("## Predictions")
code("""G, meta = gd.load_graphs(DATASET, MAX_EVENTS)
model, args = gm.load_model(RUN, CKPT, DEVICE)
P = gm.predict(model, G, estimator=ESTIMATOR)
T = gd.truth_and_reco(meta, P)
print(f"{meta['name']}: {meta['desc']}  |  {len(G)} events, model {RUN}, estimator {ESTIMATOR}")
L = lambda a, b: np.linalg.norm(a - b, axis=1)
okg = ~P["skip"] & np.isfinite(P["vtx"][:, 0]) & np.isfinite(P["aend"][:, 0])
okr = np.isfinite(T["r_vtx"][:, 0])
T["truth_from_graph"] = meta["truth"] == "graph"
base = okg & (T["keep"] if "keep" in T else True) & (T["cont"] if T["has_truth"] else True)
be8 = P["sp_cls_frac"][:, 2] >= 0.2
u_ = lambda a, b: (a - b) / np.linalg.norm(a - b, axis=1, keepdims=True)
Lg = L(P["aend"], P["vtx"])
rng = np.random.default_rng(SEED)

def select(sel):
    if not isinstance(sel, str):
        return list(sel)
    if sel == "random":
        cand = np.where(base)[0]
    elif sel == "disagree":
        if not T["has_reco"]: return []
        Lr = L(T["r_aend"], T["r_vtx"]); off = np.nanmedian((Lg - Lr)[base & okr])
        cand = np.where(base & okr & (np.abs(Lg - Lr - off) > 5))[0]
    elif sel == "no12C":
        cand = np.where(base & ~be8 & ~np.isfinite(P["cend"][:, 0]))[0]
    elif sel == "8Be":
        cand = np.where(base & be8)[0]
    elif sel == "16O":
        cand = np.where(base & ~be8)[0]
    elif sel == "flip":           # GNN alpha direction opposite to TPCReco's
        if not T["has_reco"]: return []
        cand = np.where(base & okr & ((u_(P["aend"], P["vtx"]) * u_(T["r_aend"], T["r_vtx"])).sum(1) < 0))[0]
    elif sel == "worst":          # largest alpha-length error, alpha + 12C events
        if not T["has_truth"]: return []
        err = np.abs(Lg - L(T["t_aend"], T["t_vtx"])); return list(np.argsort(-np.where(base & (T["rt"] == 1), err, -1))[:N_SHOW])
    return list(rng.choice(cand, size=min(N_SHOW, len(cand)), replace=False)) if len(cand) else []

def draw(j, tag):
    f = P["sp_cls_frac"][j]; be8 = f[2] >= 0.2                  # GNN reaction call: 8Be-like (3 alpha) or 16O-like
    pts = {"GNN": dict(v=P["vtx"][j], a=P["aend"][j], c=P["cend"][j], b=P["bend"][j] if be8 else None,
                       color="magenta", marker="o", shift_cells=7.7)}
    if T["has_reco"] and okr[j]:      # gnn_datasets subtracts the 1.54 mm AGET delay from TPCReco at 130 mbar
        pts["TPCReco"] = dict(v=T["r_vtx"][j], a=T["r_aend"][j], c=T["r_cend"][j], color="black", marker="s",
                              shift_cells=7.7 if meta["geom"] == "130" else 0.0)
    if T["has_truth"]:
        st = P["t_stops"][j] if T["truth_from_graph"] else np.zeros((0, 3))
        if len(st) == 3:          # 12C(g,a)8Be: primary alpha + the two 8Be alphas
            pts["truth"] = dict(v=T["t_vtx"][j], a=st[0], b=st[1:], color="red", marker="x", shift_cells=7.7)
        else:
            pts["truth"] = dict(v=T["t_vtx"][j], a=T["t_aend"][j], c=T["t_cend"][j], color="red", marker="x", shift_cells=7.7)
    call = "⁸Be-like (3 α)" if be8 else "¹⁶O-like (α + ¹²C)"
    info = f"GNN {call} (charge α/¹²C/⁸Be-α {f[0]:.2f}/{f[1]:.2f}/{f[2]:.2f}), α length {Lg[j]:.1f} mm"
    if T["has_reco"] and okr[j]: info += f", TPCReco {L(T['r_aend'][j:j+1], T['r_vtx'][j:j+1])[0]:.1f} mm"
    if T["has_truth"]: info += f", truth {L(T['t_aend'][j:j+1], T['t_vtx'][j:j+1])[0]:.1f} mm"
    fig = EDT.show(gd.image_of(P["src"][j]), meta["geom"], pts, f"[{tag}] row {j}, event {P['src'][j]}:  {info}",
                   out=f"{OUT}/{tag}_row{j}.png", zoom=ZOOM, thr_sigma=THR_SIGMA)
    plt.show()""")
md("## Event displays")
code("""for sel in SELECTIONS:
    rows = select(sel)
    tag = sel if isinstance(sel, str) else "list"
    print(f"=== {tag}: {len(rows)} events")
    for j in rows:
        draw(j, tag)""")
nb = nbf.v4.new_notebook(); nb["cells"] = C; nb["metadata"] = KS
if WHICH in ("all", "display"):
    nbf.write(nb, f"{B}/notebooks/GNN_event_display.ipynb")

print("written notebooks/GNN_predict_resolution.ipynb, notebooks/GNN_model_and_training.ipynb")
