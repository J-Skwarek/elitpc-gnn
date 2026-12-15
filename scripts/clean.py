"""Event cleaning: flags per event and keep-lists, from quality/all_{mc,data}.npz (quality.py + quality2.py).

Output quality/clean_{mc,data}.npz: fidx, i, flags (bitmask), and keep masks; quality/clean_summary.txt.

MC (lab/tc_<fidx>, event i)                                   removes from
  1  EMPTY        < 50 pruned 1 mm spacepoints or < 30 hits in a plane       all
  2  NOISE        > 20 % of the hit charge on pixels without true signal     all
  4  UNCONTAINED  a track start/stop outside the active volume (3 mm margin) regression
  8  EDGE         > 5 hits on the outermost 2 strips of a plane              regression
  16 TIME_EDGE    hits before cell 15 or after cell 494                      regression
  32 IMBALANCE    gain-corrected plane charges differ by > 2.5x              regression
  keep_seg = no EMPTY/NOISE      (hit/spacepoint labelling, ghost head: partial tracks are still valid examples)
  keep_reg = no flag at all     (vertex / endpoint regression: needs complete tracks)
Data (mcdata/data/img_<fidx>, event i; TPCReco rows_<fidx>)
  1  EMPTY        as MC                                                      all
  2  RECO_OUT     TPCReco vertex/ends missing or outside the active volume   eval
  4  TRUNCATED    track running out of the time window (hit charge > 200 ADC in cells >= 495,
                  or > 20 such hits in clusters >= 3 strips wide)                          eval
  8  EDGE         > 5 hits on the outermost 2 strips                         eval
  16 PILEUP       second, time-separated deposit in >= 2 planes, or hits before cell 15 (pre-trigger track)  eval
  32 ARTIFACT     (flag only) stray-cluster charge > 3 % or > 100 hits in cross-talk smear clusters
  64 SATURATED    (flag only) pixels >= 3700 ADC
  keep_eval = none of 1..16
"""
import numpy as np, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sp_study as ss

B = "/home/jovyan/TPCReco/claude_results/ml_gnn/quality"
L = []
p = L.append

M = dict(np.load(f"{B}/all_mc.npz"))
F = np.zeros(len(M["i"]), int)
F |= 1 * ((M["nsp"] < 50) | (M["nhit"].min(1) < 30))
F |= 2 * (M["lab_noise_frac"] > 0.2)
F |= 4 * (~M["contained"].astype(bool))
F |= 8 * (M["strip_edge"] > 5)
F |= 16 * ((M["cell_lo"] < 15) | (M["cell_hi"] >= 495))
F |= 32 * (M["qbal"] > 2.5)
keep_seg = (F & 3) == 0; keep_reg = F == 0
np.savez(f"{B}/clean_mc.npz", fidx=M["fidx"], i=M["i"], flags=F, keep_seg=keep_seg, keep_reg=keep_reg, rt=M["rt"])
names = {1: "EMPTY", 2: "NOISE", 4: "UNCONTAINED", 8: "EDGE", 16: "TIME_EDGE", 32: "IMBALANCE"}
p(f"MC: {len(F)} events")
for b, nm in names.items():
    p(f"  {nm:12s} {np.sum(F & b > 0):5d}  ({np.mean(F & b > 0):.1%}); only this flag: {np.sum(F == b)}")
p(f"  keep_seg {keep_seg.sum()} ({keep_seg.mean():.1%}), keep_reg {keep_reg.sum()} ({keep_reg.mean():.1%});"
  f" keep_reg by reaction: 16O {np.sum(keep_reg & (M['rt'] == 1))} / {np.sum(M['rt'] == 1)}, 8Be {np.sum(keep_reg & (M['rt'] == 6))} / {np.sum(M['rt'] == 6)}")

D = dict(np.load(f"{B}/all_data.npz"))
F = np.zeros(len(D["i"]), int)
F |= 1 * ((D["nsp"] < 50) | (D["nhit"].min(1) < 30))
out = np.zeros(len(F), bool)
for k in range(10):
    r = dict(np.load(f"{ss.CR}/mcdata/data/rows_{k}.npz", allow_pickle=True))
    m = np.where(D["fidx"] == k)[0]
    for j in m:
        i = D["i"][j]
        P = [np.array([r[f"x{n}"][i], r[f"y{n}"][i], r[f"z{n}"][i]]) for n in ("Vtx", "AlphaEnd", "CarbonEnd")]
        out[j] = not all(np.all(np.isfinite(x)) and ss.inside(x) for x in P)
F |= 2 * out
F |= 4 * ((D["late_q"] > 200) | (D["late_cells"] > 20))
F |= 8 * (D["strip_edge"] > 5)
F |= 16 * ((D["pileup"] > 0) | (D["cell_lo"] < 15))
F |= 32 * ((D["minor_q"] > 0.03) | (D["smear_hits"] > 100))
F |= 64 * (D["nsat"] > 0)
keep_eval = (F & 31) == 0
np.savez(f"{B}/clean_data.npz", fidx=D["fidx"], i=D["i"], flags=F, keep_eval=keep_eval)
names = {1: "EMPTY", 2: "RECO_OUT", 4: "TRUNCATED", 8: "EDGE", 16: "PILEUP", 32: "ARTIFACT", 64: "SATURATED"}
p(f"data: {len(F)} events")
for b, nm in names.items():
    p(f"  {nm:12s} {np.sum(F & b > 0):5d}  ({np.mean(F & b > 0):.1%}); only this flag: {np.sum(F == b)}")
p(f"  keep_eval {keep_eval.sum()} ({keep_eval.mean():.1%}); of which ARTIFACT-flagged {np.sum(keep_eval & (F & 32 > 0))}, SATURATED {np.sum(keep_eval & (F & 64 > 0))}")
p("stray-hit comparison (hits in clusters < 5 % of the plane charge, sum over planes): "
  f"MC median/p90 {np.median(M['minor_hits']):.0f}/{np.percentile(M['minor_hits'], 90):.0f}, "
  f"data {np.median(D['minor_hits']):.0f}/{np.percentile(D['minor_hits'], 90):.0f}; thin (<= 2 strips) data p90 {np.percentile(D['thin_hits'], 90):.0f}")
open(f"{B}/clean_summary.txt", "w").write("\n".join(L) + "\n"); print("\n".join(L))
