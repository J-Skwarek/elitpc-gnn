"""Build ELITPC_analysis_GNN.ipynb: a copy of PythonAnalysis/ipynb/ELITPC_analysis.ipynb (TPCReco MC resolution and
efficiency plots) with the same plotting_functions calls, made for the GNN and for TPCReco on the SAME MC events,
plus a generalisation check and the real-data comparison. Execute with nbclient (python3 kernel)."""
import os, sys, nbformat as nbf
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import REPO as REPO_DIR
from nb_guide import GUIDE
RUN = os.environ.get("RUN", "v0_mirror")          # trained model (runs/<RUN>/), inference files infer/*_<RUN>.npz
V0 = RUN == "v0_mirror"
EST = "E0" if V0 else os.environ.get("EST", "A")      # event estimator of the inference files (A = gm.estimate_A)
INF = RUN + ("_A" if EST == "A" else "")             # infer/*_<INF>.npz (infer_A.py writes *_<run>_A.npz)
nb = nbf.v4.new_notebook()
C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s))
code = lambda s: C.append(nbf.v4.new_code_cell(s))

md("""# ELITPC analysis — GNN v0 vs TPCReco

Copy of `PythonAnalysis/ipynb/ELITPC_analysis.ipynb` that makes **the same plots with the same `plotting_functions`**
(`plotEndPointRes`, `plotLengthPull`, `plotLengthPullEvolution`, `plotOpeningAngleCos`, `plotEffMaps`, UVWT residuals).
Each plot is made twice: once for the GNN and once for TPCReco.

**Sample.** 130 mbar / 1764 V MC at Eγ = 9.78 MeV, 4 × 1000 events: `claude_results/mcdata/mc/E9.78_c*`, digitised with
the "best" MC-vs-data electronics model (`mcdata/dig/PEventTPC_E9.78_c*_best`).
- **TPCReco:** `makeTrackTree` output from the MC-vs-data study (`mcdata/reco/E9.78_c*_best`).
- **GNN:** `ml_gnn/runs/v0_mirror/last.pt`, run on the same images (`scripts/build_infer.py`, `scripts/infer_gnn.py`).
- **Independence:** these events are not in the GNN training set (training MC used seed + 1000).

The original notebook uses the 190 mbar two-prong gun sample (`resources/TPCReco_MC_final_sample.root`), which has a
different pressure, drift velocity and Eγ spectrum. The v0 GNN was trained only at 130 mbar, so that sample is not
used here.

**Conventions.**
- RECO − GEN as in the original. "_sim" = MC truth (trigger-shifted vertex, Geant stop points).
- TPCReco runs on the RAW image, so its z contains the 7.7-cell AGET delay. We subtract the known 1.54 mm
  (`sp_study.SHIFT_MM`) so that both algorithms are compared in the truth frame.
- Only ¹⁶O(γ,α)¹²C events are used (as in the original two-prong sample). ⁸Be events are excluded.
""")

md(GUIDE)
code(("""from datetime import datetime
import importlib, sys, os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import Image, display

from pathlib import Path
REPO = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "scripts" / "paths.py").exists())   # the repository
sys.path.insert(0, str(REPO / "scripts"))
from paths import WORK as ML, RUNS, TPCRECO_PYTHON   # ML: working area with graphs_*/, infer/ (see scripts/paths.py)
sys.path.append(TPCRECO_PYTHON)                       # TPCReco PythonAnalysis/python: plotting_functions, utility_functions
import plotting_functions as plf
import utility_functions as utils
import compare_lib as L

RUN = "__RUN__"          # model
INF = "__INF__"          # inference files infer/*_<INF>.npz (suffix _A: estimator A, as in notebooks/*.ipynb)
BASE = f"{ML}/nb_analysis" + ("" if RUN == "v0_mirror" else "/" + RUN)
for d in ("gnn", "tpcreco", "gnn_E9.85", "tpcreco_E9.85"):
    os.makedirs(f"{BASE}/{d}/fig_png", exist_ok=True)
def figdir(d):          # plotting_functions saves to ./fig_png/<name>.png: one folder per algorithm
    os.chdir(f"{BASE}/{d}")

params = {'legend.fontsize': 'xx-large', 'figure.figsize': (10, 7), 'axes.labelsize': 'xx-large',
          'axes.titlesize': 'xx-large', 'xtick.labelsize': 'xx-large', 'ytick.labelsize': 'xx-large'}
plt.rcParams.update(params)""").replace("__RUN__", RUN).replace("__INF__", INF))

md("### Load the dataset and convert to pandas DataFrame")
code("""M = L.mc(run=INF)                     # one row per generated event: truth t_*, TPCReco r_*, GNN g_*
cols = (utils.columns_XYZ if hasattr(utils, "columns_XYZ") else utils.columnsXYZ)        # xVtx, xAlpha, xCarbon, yVtx, ... (same layout as the original notebook)

def to_df(S, algo, sel):
    t = {"Vtx": S["t_vtx"], "Alpha": S["t_aend"], "Carbon": S["t_cend"]}
    r = {"Vtx": S[algo + "_vtx"], "Alpha": S[algo + "_aend"], "Carbon": S[algo + "_cend"]}
    d = {}
    for c in cols:
        j, p = "xyz".index(c[0]), c[1:]
        d[c + "_sim"] = t[p][sel, j]; d[c + "_reco"] = r[p][sel, j]
    return pd.DataFrame(d).astype("float64")

o16 = M["rt"] == 1
ok_g = np.isfinite(M["g_vtx"][:, 0]); ok_r = np.isfinite(M["r_vtx"][:, 0])
res_sel = o16 & M["cont"] & ok_g & ok_r        # resolution plots: contained 16O events reconstructed by BOTH
df_gnn, df_tpc = to_df(M, "g", res_sel), to_df(M, "r", res_sel)
print(f"generated {len(o16)}, 16O {o16.sum()}, contained 16O {np.sum(o16 & M['cont'])}")
print(f"  GNN output: {np.sum(o16 & M['cont'] & ok_g)}, TPCReco alpha+C (eventType 3): {np.sum(o16 & M['cont'] & ok_r)}, both: {res_sel.sum()}")""")

md("""### Event display (GNN)
UVW projections of a few events. Colours are the GNN hit classes; symbols mark the endpoints (vertex, α end, ¹²C end)
for truth, the GNN and TPCReco.""")
code("""import event_display as ED
H = dict(np.load(f"{ML}/infer/mc_c0_{INF}_hits.npz"))
rows = np.where(res_sel & (M["chunk"] == 0))[0][:3]
evs = [int(np.where((H["src"][:, 1] == 0) & (H["src"][:, 2] == M["i"][r]))[0][0]) for r in rows]
pts = [{"truth": ("o", "k", [M["t_vtx"][r], M["t_aend"][r], M["t_cend"][r]]),
        "GNN": ("x", "m", [M["g_vtx"][r], M["g_aend"][r], M["g_cend"][r]]),
        "TPCReco": ("+", "tab:orange", [M["r_vtx"][r], M["r_aend"][r], M["r_cend"][r]])} for r in rows]
ED.show(H, evs, pts, f"{BASE}/event_display_mc.png", "MC E9.78")
display(Image(f"{BASE}/event_display_mc.png"))""")

md("### Resolution plots in XYZ — GNN")
code("""figdir("gnn")
plf.plotEndPointRes(df=df_gnn, edge="Vtx", coordinates=["x", "y", "z"])
plf.plotEndPointRes(df=df_gnn, edge="Alpha", coordinates=["x", "y", "z"])
plf.plotEndPointRes(df=df_gnn, edge="Carbon", coordinates=["x", "y", "z"])

plf.plotLengthPull(df_gnn, partName="Alpha")
plf.plotLengthPull(df_gnn, partName="Carbon")
plf.plotLengthPullEvolution(df_gnn)
plf.plotOpeningAngleCos(df_gnn)""")

md("### Resolution plots in XYZ — TPCReco (same events)")
code("""figdir("tpcreco")
plf.plotEndPointRes(df=df_tpc, edge="Vtx", coordinates=["x", "y", "z"])
plf.plotEndPointRes(df=df_tpc, edge="Alpha", coordinates=["x", "y", "z"])
plf.plotEndPointRes(df=df_tpc, edge="Carbon", coordinates=["x", "y", "z"])

plf.plotLengthPull(df_tpc, partName="Alpha")
plf.plotLengthPull(df_tpc, partName="Carbon")
plf.plotLengthPullEvolution(df_tpc)
plf.plotOpeningAngleCos(df_tpc)""")

md("""### Efficiency maps as a function of detector azimuthal and polar angles
The selections are the same as in the original notebook:
- **Denominator:** α end inside |x| < 140, |y| < 90, |z| < 60 mm.
- **Numerator:** pullAlpha / dAlpha_sim < 0.05.

Here the denominator includes every generated ¹⁶O event. An event without a reconstruction (GNN graph cut, or
TPCReco eventType ≠ 3) counts as a failure.

Note that the original numerator is one-sided: any too-short α passes. The two-sided version, |pull|/d < 0.05, is
printed below the plots.""")
code("""def eff_df(algo):
    sel = o16
    d = to_df(M, algo, sel)
    for p in ("Alpha", "Carbon"):
        ds = np.sqrt(sum((d[c + p + "_sim"] - d[c + "Vtx_sim"]) ** 2 for c in "xyz"))
        dr = np.sqrt(sum((d[c + p + "_reco"] - d[c + "Vtx_reco"]) ** 2 for c in "xyz"))
        d["d" + p + "_sim"], d["d" + p + "_reco"], d["pull" + p] = ds, dr, dr - ds
    return d

for name, algo in (("GNN", "g"), ("TPCReco", "r")):
    figdir("gnn" if algo == "g" else "tpcreco")
    d = eff_df(algo)
    num = (d["pullAlpha"] / d["dAlpha_sim"] < 0.05)
    den = (np.abs(d["xAlpha_sim"]) < 140) & (np.abs(d["yAlpha_sim"]) < 90) & (np.abs(d["zAlpha_sim"]) < 60)
    plf.plotEffMaps(d, num, den)
    plt.suptitle(name)
    plt.savefig("fig_png/eff_maps.png", bbox_inches="tight")
    two = (np.abs(d["pullAlpha"]) / d["dAlpha_sim"] < 0.05)
    print(f"{name}: efficiency (original, one-sided) = {np.sum(num & den) / den.sum():.3f}, "
          f"two-sided |pull|/d < 0.05: {np.sum(two & den) / den.sum():.3f}, "
          f"|pull| < 1 mm: {np.sum((np.abs(d['pullAlpha']) < 1) & den) / den.sum():.3f}   (N = {den.sum()})")""")

md("""### Resolution plots in UVWT
`utils.XYZtoUVWT_single` hard-codes the 190 mbar drift velocity (6.46 mm/µs). At 130 mbar / 1764 V the geometry file
gives 5.0 mm/µs (0.2 mm per 40 ns cell). The local copy below differs from it **only** in that constant.""")
code("""def XYZtoUVWT_130(data):
    referencePoint = np.array([-138.9971, 98.25]); phi = np.pi / 6.0; stripPitch = 1.5
    samplingFrequency = 25.0; driftVelocity = 5.0          # mm/us at 130 mbar / 1764 V (geometry file)
    f = 1.0 / samplingFrequency * driftVelocity; triggerDelay = 5
    u = -(data[:, 1] - 99.75)
    v = (data[:, 0] - referencePoint[0]) * np.cos(phi) - (data[:, 1] - referencePoint[1]) * np.sin(phi)
    w = (data[:, 0] - referencePoint[0]) * np.cos(-phi) - (data[:, 1] - referencePoint[1]) * np.sin(-phi) + 98.75
    t = data[:, 2] / f + 256 + triggerDelay
    return np.stack((u / stripPitch, v / stripPitch, w / stripPitch, t), axis=1)

def to_df_uvwt(dfx):
    d = {}
    for suf in ("_sim", "_reco"):
        for p in ("Vtx", "Alpha", "Carbon"):
            u = XYZtoUVWT_130(np.stack([dfx["x" + p + suf], dfx["y" + p + suf], dfx["z" + p + suf]], 1))
            for j, c in enumerate("uvwt"):
                d[c + p + suf] = u[:, j]
    return pd.DataFrame(d)

for name, dfx, fd in (("GNN", df_gnn, "gnn"), ("TPCReco", df_tpc, "tpcreco")):
    figdir(fd); du = to_df_uvwt(dfx); print(name)
    plf.plotEndPointRes(df=du, edge="Vtx", coordinates=["u", "v", "w", "t"])
    plf.plotEndPointRes(df=du, edge="Alpha", coordinates=["u", "v", "w", "t"])
    plf.plotEndPointRes(df=du, edge="Carbon", coordinates=["u", "v", "w", "t"])""")

md("""### Summary table
The μ and σ values are the mean and std of GEN − RECO, as in `plotEndPointRes`, so they are sensitive to tails.
σ_rob = 0.7413 × IQR. The length columns are RECO − GEN.""")
code("""rob = lambda x: 0.7413 * np.subtract(*np.nanpercentile(x, [75, 25]))
rows = []
for name, d in (("GNN", df_gnn), ("TPCReco", df_tpc)):
    r = {"algo": name}
    for p in ("Vtx", "Alpha", "Carbon"):
        for c in "xyz":
            x = d[c + p + "_sim"] - d[c + p + "_reco"]
            r[f"{c}{p} mu"] = x.mean(); r[f"{c}{p} sig"] = x.std(); r[f"{c}{p} sig_rob"] = rob(x)
    for p in ("Alpha", "Carbon"):
        x = d["pull" + p]
        r[f"L{p} mu"] = x.mean(); r[f"L{p} median"] = x.median(); r[f"L{p} sig"] = x.std(); r[f"L{p} sig_rob"] = rob(x)
    rows.append(r)
summary = pd.DataFrame(rows).set_index("algo").T
pd.set_option("display.max_rows", 100)
summary.round(3)""")

md("""## Generalisation check: does the GNN measure the track end, or recall it?
In this MC the beam is mono-energetic and there is no α range straggling. The truth α length is therefore an exact
function of the emission angle (residual 0.001 mm). A network trained only at 9.78 MeV can predict the α end from the
vertex and the direction without "seeing" the Bragg peak.

We test this on MC generated at a different Eγ, running the unchanged model and unchanged TPCReco:
- 9.85 MeV, "best" electronics: the α is about 1.8 mm longer.
- 9.5 MeV, "base" electronics: the α is about 6 mm shorter.

A measuring algorithm keeps its bias; a recalling one is pulled towards the 9.78 MeV lengths.""")
code("""figdir("gnn_E9.85")
gen = {}
for E, var in (("9.78", "best"), ("9.85", "best"), ("9.85", "base"), ("9.85", "tails"), ("9.5", "base")):
    S = L.mc(run=INF, E=E, var=var, chunks=[0])
    sel = (S["rt"] == 1) & S["cont"] & np.isfinite(S["g_vtx"][:, 0]) & np.isfinite(S["r_vtx"][:, 0])
    Lt = L.length(S["t_vtx"], S["t_aend"])[sel]
    out = {"N": int(sel.sum()), "true L median": np.median(Lt)}
    for name, a in (("GNN", "g"), ("TPCReco", "r")):
        dl = L.length(S[a + "_vtx"], S[a + "_aend"])[sel] - Lt
        dv = L.length(S[a + "_vtx"], S["t_vtx"])[sel]
        out[f"{name} L bias"] = np.median(dl); out[f"{name} L sig_rob"] = rob(dl); out[f"{name} vtx median"] = np.median(dv)
    gen[f"E{E} {var}"] = out
    if (E, var) == ("9.85", "best"):
        S85, sel85 = S, sel
pd.DataFrame(gen).T.round(2)""")
code("""print(f"GNN {RUN} at Eγ = 9.85 MeV")
figdir("gnn_E9.85"); plf.plotLengthPull(to_df(S85, "g", sel85), partName="Alpha")
print("TPCReco at Eγ = 9.85 MeV")
figdir("tpcreco_E9.85"); plf.plotLengthPull(to_df(S85, "r", sel85), partName="Alpha")""")

md("""## Real data (run 2022-08-22T22:03, 130 mbar)
GNN and TPCReco on the same 2780 clean α+C candidates (`quality/clean_data.npz` keep_eval). There is no truth, so we
compare:
1. the α length vs cos θ_beam band of each algorithm with the MC-truth band at 9.78 MeV;
2. event-by-event differences, set against the same differences on MC.

Events are tagged ¹⁶O when the TPCReco α range ≥ 49 mm (the tag used in the MC-vs-data study).""")
code("""D = L.data(run=INF); k = D["keep"] & np.isfinite(D["g_vtx"][:, 0])
o16d = k & (D["r_alphaRange"] >= 49)
m = M["cont"] & o16 & ok_g & ok_r
Lt, ct = L.length(M["t_vtx"], M["t_aend"]), L.cos_beam(M["t_vtx"], M["t_aend"])
band = np.polyfit(ct[m], Lt[m], 4)
fig, ax = plt.subplots(2, 2, figsize=(14, 10), layout="tight")
xs = np.linspace(-1, 1, 100)
for j, (name, a) in enumerate((("GNN", "g"), ("TPCReco", "r"))):
    for i, (lab, S, s) in enumerate((("MC 9.78", M, m), ("data", D, o16d))):
        Lr, cr = L.length(S[a + "_vtx"], S[a + "_aend"]), L.cos_beam(S[a + "_vtx"], S[a + "_aend"])
        ax[i, j].plot(cr[s], Lr[s], ".", ms=2, alpha=0.5)
        ax[i, j].plot(xs, np.polyval(band, xs), "k-", lw=1, label="MC truth band (9.78 MeV)")
        res = (Lr - np.polyval(band, cr))[s]
        ax[i, j].set_title(f"{name}, {lab}: residual median {np.median(res):+.2f} mm, σ_rob {rob(res):.2f} mm", fontsize=13)
        ax[i, j].set_xlabel(r"cos$\\theta_{beam}$ (α)"); ax[i, j].set_ylabel("α length [mm]"); ax[i, j].set_ylim(0, 100)
        ax[i, j].legend(fontsize=11)
plt.show()""")
code("""fig, ax = plt.subplots(1, 3, figsize=(18, 5), layout="tight")
dl_d = (L.length(D["g_vtx"], D["g_aend"]) - L.length(D["r_vtx"], D["r_aend"]))[o16d]
dl_m = (L.length(M["g_vtx"], M["g_aend"]) - L.length(M["r_vtx"], M["r_aend"]))[m]
b = np.linspace(-60, 20, 81)
ax[0].hist(dl_m, b, density=True, histtype="step", lw=2, label="MC 9.78"); ax[0].hist(dl_d, b, density=True, histtype="step", lw=2, label="data")
ax[0].set_xlabel("α length GNN − TPCReco [mm]"); ax[0].set_yscale("log"); ax[0].legend()
dv_d = L.length(D["g_vtx"], D["r_vtx"])[o16d]; dv_m = L.length(M["g_vtx"], M["r_vtx"])[m]
b = np.linspace(0, 30, 61)
ax[1].hist(dv_m, b, density=True, histtype="step", lw=2, label="MC 9.78"); ax[1].hist(dv_d, b, density=True, histtype="step", lw=2, label="data")
ax[1].set_xlabel("|vertex GNN − TPCReco| [mm]"); ax[1].set_yscale("log"); ax[1].legend()
Lr_d = L.length(D["r_vtx"], D["r_aend"])
off = np.median(dl_m)          # GNN - TPCReco alpha length expected from MC (TPCReco is short)
bad = o16d & (np.abs(L.length(D["g_vtx"], D["g_aend"]) - Lr_d - off) > 5)
b = np.linspace(40, 100, 31)
ax[2].hist(Lr_d[o16d], b, histtype="step", lw=2, label="all 16O-tagged"); ax[2].hist(Lr_d[bad], b, histtype="step", lw=2, label="GNN disagrees (>5 mm)")
ax[2].set_xlabel("TPCReco α length [mm]"); ax[2].legend()
plt.show()
cz = np.abs(L.cos_beam(D["r_vtx"][:, [2, 1, 0]], D["r_aend"][:, [2, 1, 0]]))   # |cos| to the drift axis z
print(f"16O-tagged data events: {o16d.sum()}, GNN α length differs from TPCReco by > 5 mm (after the MC offset {off:+.1f} mm): {bad.sum()} ({bad.sum() / o16d.sum():.0%})")
print(f"  same on MC: {np.mean(np.abs(dl_m - off) > 5):.1%}")
for lo, hi in ((0, .2), (.2, .5), (.5, 1.01)):
    s = o16d & (cz >= lo) & (cz < hi); print(f"  |cos θ_z| {lo}-{hi}: {bad[s].mean():.0%} of {s.sum()}")
s = o16d & (Lr_d > 65); print(f"  TPCReco α length > 65 mm (the unexplained long-α population): {bad[s].mean():.0%} of {s.sum()}")""")
md("""Random examples of data events where the GNN disagrees with TPCReco (top) and agrees with it (bottom).
Colours are the GNN hit classes; ○ = TPCReco endpoints, × = GNN endpoints.""")
if V0:
    code("""display(Image(f"{REPO}/fig/v0/data_bad.png"))
display(Image(f"{REPO}/fig/v0/data_good.png"))""")
else:
    code("""Hd = dict(np.load(f"{ML}/infer/data_{INF}_hits.npz"))
rng = np.random.default_rng(1)
for tag, sel in (("bad", bad), ("good", o16d & ~bad)):
    rows = rng.choice(np.where(sel)[0], size=min(4, sel.sum()), replace=False)
    evs = [int(np.where((Hd["src"][:, 1] == D["file"][r]) & (Hd["src"][:, 2] == D["i"][r]))[0][0]) for r in rows]
    pts = [{"GNN": ("x", "m", [D["g_vtx"][r], D["g_aend"][r], D["g_cend"][r]]),
            "TPCReco": ("o", "tab:orange", [D["r_vtx"][r] , D["r_aend"][r], D["r_cend"][r]])} for r in rows]
    ED.show(Hd, evs, pts, f"{BASE}/data_{tag}.png", f"data, GNN {'disagrees' if tag == 'bad' else 'agrees'}")
    display(Image(f"{BASE}/data_{tag}.png"))""")

md("""## Truth-free resolution checks (MC and data)
Neither algorithm is a reference on data, so these use only physics constraints (`scripts/data_checks.py`), for
¹⁶O(γ,α)¹²C events tagged by both algorithms:
- **Eγ from the α alone:** α energy from its length (E(R) from Geant4 truth) and its angle to the beam, two-body
  kinematics. The beam is nearly mono-energetic, so a narrower peak means a better measurement. "fwd − bwd" is the
  shift between α emitted forward and backward, which should be 0.
- **p_T balance:** |p_T(α) + p_T(¹²C)| perpendicular to the beam (MeV/c). The truth value is not 0 because the
  energy-from-range tables are only approximate for ¹²C.
- **Beam spot:** σ_rob of the vertex y.
- **Band:** scatter of the α length around a free 4th-order fit vs cos θ_beam of the same algorithm.

The MC rows use the E9.78 sample (toy ionisation, mono-energetic, no straggling), so the MC-truth row is idealised.""")
code("""import data_checks as DC
T, info = DC.run(INF)
print(info)
T.round(3)""")

if V0:
    md("""## Conclusions (v0)
    - **On the 9.78 MeV MC** the GNN beats TPCReco by a wide margin on every `plotting_functions` metric: vertex,
      endpoints, α length (TPCReco is about 3.4 mm short) and efficiency.
    - **Most of that α-length advantage is recall, not measurement.** At 9.85 MeV the GNN is biased by −1.7 mm, i.e. it
      returns nearly the 9.78 MeV length. Its vertex error also grows from 0.09 to 0.4–0.7 mm. TPCReco's bias stays
      between −3.4 and −3.9 mm. The training MC has a single Eγ and no straggling, so the network learned the kinematics.
    - **On data** the GNN disagrees badly with TPCReco in 45 % of ¹⁶O-tagged events (4 % on MC). Those events are steep
      tracks, long-α events (all of the > 65 mm population), ⁸Be events that the range tag marks as ¹⁶O, and flat
      events. The hit segmentation fragments tracks (C–α–C) whenever a track does not look like the 9.78 MeV training
      set.
    - **Next step: retrain on broad MC.** That means a flat Eγ spectrum (e.g. 8.5–12 MeV), both reactions, range
      straggling, and data-like stray hits. This needs MC generation in the TPCReco environment.
    """)
else:
    cf = f"{REPO_DIR}/nb_analysis/{RUN}/conclusions.md"
    if os.path.exists(cf):
        md(open(cf).read())

if not V0:     # retitle the copied introduction for the new model
    INFO = {"v1_geant": "trained on Geant4 MC (flat Eγ 8.5–11.5 MeV, both reactions, straggling, real noise)",
            "v1_toy": "trained on toy MC with straggling (flat Eγ 8.5–11.5 MeV, both reactions, real noise)"}
    C[0].source = (C[0].source.replace("GNN v0 vs TPCReco", f"GNN {RUN} vs TPCReco")
                   .replace("`ml_gnn/runs/v0_mirror/last.pt`", f"`ml_gnn/runs/{RUN}/best.pt`, {INFO.get(RUN, '')},")
                   .replace("(`scripts/build_infer.py`, `scripts/infer_gnn.py`)",
                            "(`scripts/build_infer.py`, `scripts/infer_A.py`; event estimator A, as in `notebooks/`)")
                   .replace("these events are not in the GNN training set (training MC used seed + 1000)",
                            "these events are not in the GNN training set (independent seeds)")
                   .replace("The v0 GNN was trained only at 130 mbar", "This GNN was trained only at 130 mbar"))
if V0:
    C[0].source = C[0].source.replace("# ELITPC analysis — GNN v0 vs TPCReco", "# ELITPC analysis — GNN v0 vs TPCReco (historical)\n\n"
        "**Historical:** the first model (`v0_mirror`), trained on a single Eγ without straggling. It memorised the\n"
        "kinematics (see the conclusions at the end) and is superseded by `v1_geant`, see `ELITPC_analysis_GNN_v1_geant.ipynb`.", 1)
nb["cells"] = C
nb["metadata"] = {"kernelspec": {"display_name": "Python 3 (ipykernel)", "language": "python", "name": "python3"}}
nbf.write(nb, f"{REPO_DIR}/ELITPC_analysis_GNN" + ("" if V0 else "_" + RUN) + ".ipynb")
print("written")
