"""Electronics + noise for MC with per-track truth -> images with per-pixel particle labels.

  make_labels.py <mc_tc.root> <outprefix> [--seed N] [--nonoise]

Input: mcRunController output with the TrackCharge branch (tc_track/dir/sec/strip/cell/q = true charge per
generator track before electronics) plus SimEvent.

Same model as mcdata/scripts/digitize.py "best" variant (130 mbar / 1764 V MC-vs-data tuning), but applied to each
track separately (every step is linear), so the true signal of each track is known after electronics:
  scale 5.21 ADC/unit, plane gains 0.877/1.062/1.061, 12C charge x0.79 (exact here: the CARBON_12 track),
  spatial leak eta=0.15 lambda=20 strips, 232 ns AGET response with a 10 % slow tail (tau 40 cells),
  + one real noise event (data, eventType 0), clip at 3780 ADC per channel.
Outputs (section-summed, (3, 256, 512) per event, index [dir, strip number, cell]):
  <out>_img.npy   float32 (N,3,256,512)  observed image (what the data look like)
  <out>_sig.npy   float16 (N,3,256,512)  total true signal (no noise)
  <out>_lab.npy   int8    (N,3,256,512)  track index with the largest signal in the pixel, -1 where signal < 1 ADC
  <out>_frac.npy  float16 (N,3,256,512)  signal fraction of that track
  <out>_truth.npz per event/track truth: reaction type, track pid/start/stop/energy, SimHits (pos, edep) per track
"""
import os, sys, glob, argparse, numpy as np, uproot
from scipy.fft import rfft, irfft
from scipy.signal import fftconvolve
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import CR, TPCRECO_BUILD
import deco_tools as dt_

ap = argparse.ArgumentParser()
ap.add_argument("inp"); ap.add_argument("out")
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--nonoise", action="store_true")
ap.add_argument("--scale", type=float, default=5.21)
ap.add_argument("--gains", default="0.877,1.062,1.061")
ap.add_argument("--cscale", type=float, default=0.79)
ap.add_argument("--ttail", default="0.10,40")
ap.add_argument("--stail", default="0.15,20")
a = ap.parse_args()

SAT = 3780.0
GAINS = np.array([float(v) for v in a.gains.split(",")])
EPS, TAU = (float(v) for v in a.ttail.split(","))
ETA, LAM = (float(v) for v in a.stail.split(","))
H = dt_.aget_response(232.0, 40.0)
HF = rfft(H, n=1024)
if EPS > 0:
    tk = np.exp(-np.arange(1024) / TAU); tk /= tk.sum()
    ht = irfft(rfft(H, n=1024) * rfft(tk, n=1024), n=1024)
    HF = (1 - EPS) * HF + EPS * rfft(ht, n=1024) * (H.sum() / ht.sum())
dn = np.arange(-255, 256); LK = np.exp(-np.abs(dn) / LAM); LK[255] = 0; LK /= LK.sum()

NOISE = [np.load(f, mmap_mode="r") for f in sorted(glob.glob(f"{CR}/mcdata/data/noise_*.npy"))]
NOISE = [(n, i) for n in NOISE for i in range(len(n))]


def electronics(raw):
    """raw (3,3,256,512) true charge of one track -> signal after scale, gains, leak, AGET (no noise)."""
    x = raw * a.scale * GAINS[:, None, None, None]
    if ETA > 0:
        y = x * (1 - ETA)
        for d in range(3):
            y[d] += ETA * fftconvolve(x[d], LK[None, :, None], mode="same", axes=1)
        x = y
    p = np.zeros(x.shape[:-1] + (1024,)); p[..., :512] = x
    return irfft(rfft(p, axis=-1) * HF, n=1024, axis=-1)[..., :512]


# ---- truth (PyROOT) -------------------------------------------------------------------------------------------
import ROOT
ROOT.gROOT.SetBatch(True)
B = TPCRECO_BUILD
ROOT.gSystem.Load(f"{B}/DataFormats/libTPCDataFormats.so"); ROOT.gSystem.Load(f"{B}/MonteCarlo/UtilsMC/libTPCUtilsMC.so")
f = ROOT.TFile.Open(a.inp); tr = f.Get("TPCData"); tr.SetBranchStatus("Event*", 0)
T = {k: [] for k in ("rt", "vtx", "ntrk")}
TK = {k: [] for k in ("ev", "pid", "E", "range", "start", "stop", "contained")}
SH = {k: [] for k in ("ev", "trk", "pos", "e")}
v3 = lambda v: [v.X(), v.Y(), v.Z()]
n = tr.GetEntries()
for i in range(n):
    tr.GetEntry(i); se = tr.SimEvent
    T["rt"].append(int(se.GetReactionType())); T["vtx"].append(v3(se.GetTrigShiftedVertexPosition()))
    tracks = list(se.GetTracks()); T["ntrk"].append(len(tracks))
    for k, x in enumerate(tracks):
        TK["ev"].append(i); TK["pid"].append(int(x.GetPrimaryParticle().GetID()))
        TK["E"].append(x.GetPrimaryParticle().GetKineticEnergy()); TK["range"].append(x.GetRange())
        TK["start"].append(v3(x.GetStart())); TK["stop"].append(v3(x.GetStop())); TK["contained"].append(bool(x.IsFullyContained()))
        for h in x.GetHits():
            SH["ev"].append(i); SH["trk"].append(k); SH["pos"].append(v3(h.GetPosition())); SH["e"].append(h.GetEnergy())
np.savez(a.out + "_truth.npz", **{k: np.array(v) for k, v in T.items()},
         **{"trk_" + k: np.array(v) for k, v in TK.items()}, **{"hit_" + k: np.array(v, np.float32 if k in ("pos", "e") else np.int32) for k, v in SH.items()})
trk_pid = np.array(TK["pid"]); trk_ev = np.array(TK["ev"])

# ---- images ---------------------------------------------------------------------------------------------------
t = uproot.open(a.inp)["TPCData"]
C = t.arrays(["tc_track", "tc_dir", "tc_sec", "tc_strip", "tc_cell", "tc_q"], library="np")
rng = np.random.default_rng(a.seed)
mm = lambda s, dt: np.lib.format.open_memmap(f"{a.out}_{s}.npy", mode="w+", dtype=dt, shape=(n, 3, 256, 512))
IMG, SIG, LAB, FRAC = mm("img", np.float32), mm("sig", np.float16), mm("lab", np.int8), mm("frac", np.float16)
for i in range(n):
    pids = trk_pid[trk_ev == i]
    trk = C["tc_track"][i]
    total = np.zeros((3, 3, 256, 512))
    best = np.zeros((3, 256, 512)); lab = np.full((3, 256, 512), -1, np.int8); ssum = np.zeros((3, 256, 512))
    for k in np.unique(trk):
        m = trk == k
        raw = np.zeros((3, 3, 256, 512))
        np.add.at(raw, (C["tc_dir"][i][m], C["tc_sec"][i][m], C["tc_strip"][i][m], C["tc_cell"][i][m]), C["tc_q"][i][m])
        if T["rt"][i] == 1 and pids[k] == 2:          # 16O(g,a)12C: quenched 12C charge
            raw *= a.cscale
        s = electronics(raw)
        total += s
        s2 = s.sum(axis=1)
        upd = s2 > best
        best = np.where(upd, s2, best); lab = np.where(upd, k, lab)
        ssum += s2
    obs = total
    if not a.nonoise:
        k = rng.integers(len(NOISE)); obs = obs + NOISE[k][0][NOISE[k][1]]
    obs = np.minimum(obs, SAT)
    IMG[i] = obs.sum(axis=1)
    SIG[i] = ssum
    lab[ssum < 1.0] = -1
    LAB[i] = lab
    FRAC[i] = np.where(ssum > 0, best / np.maximum(ssum, 1e-9), 0)
    if i % 100 == 0:
        print(i, flush=True)
for X in (IMG, SIG, LAB, FRAC):
    X.flush()
print("done", a.out, n)
