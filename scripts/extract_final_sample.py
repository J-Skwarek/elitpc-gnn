"""Extract resources/TPCReco_MC_final_sample.root (the 190 mbar two-prong gun MC used in ELITPC_analysis.ipynb for
the TPCReco/CNN plots) into the formats of this study:
  cnnref/final_img.npy    (N, 3, 256, 512) float32: Event/myChargeMap (strip, cell) summed over sections (= the CNN input before
                          the per-event max normalisation in io_functions.generator)
  cnnref/final_truth.npz  sim_start/sim_end (N, 2, 3) and pid (N, 2) of SimEvent/mySegments; reco_* the same for RecoEvent
"""
import uproot, numpy as np, awkward as ak
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import WORK
# TPCReco resources/ file (the CNN reference MC sample); env TPCRECO_FINAL_SAMPLE
P = os.environ.get("TPCRECO_FINAL_SAMPLE", "/home/jovyan/TPCReco/resources/TPCReco_MC_final_sample.root") + ":TPCData"
O = f"{WORK}/cnnref"
t = uproot.open(P); N = t.num_entries
img = np.lib.format.open_memmap(f"{O}/final_img.npy", mode="w+", dtype=np.float32, shape=(N, 3, 256, 512))
j = 0      # the dense Event/myChargeArray branch is empty in this file: fill from the sparse map (dir, sec, strip, cell)
K = [f"Event/myChargeMap/myChargeMap.first._{q}" for q in range(4)] + ["Event/myChargeMap/myChargeMap.second"]
for arr in t.iterate(K, step_size=100, library="np"):
    for e in range(len(arr[K[4]])):
        d, s_, st, c, q = (np.asarray(arr[k][e]) for k in K)
        ok = (c >= 0) & (c < 512) & (st >= 0) & (st < 256)
        im = np.zeros((3, 256, 512), np.float32)
        np.add.at(im, (d[ok], st[ok], c[ok]), q[ok].astype(np.float32))     # summed over sections
        img[j] = im; j += 1
img.flush()
def seg(prefix):
    d = t.arrays([f"{prefix}/mySegments/mySegments.myStart", f"{prefix}/mySegments/mySegments.myEnd", f"{prefix}/mySegments/mySegments.pid"], library="ak")
    v = lambda x: np.stack([ak.to_numpy(ak.fill_none(ak.pad_none(x[c], 2, clip=True), np.nan)) for c in ("fX", "fY", "fZ")], -1)
    return (v(d[f"{prefix}/mySegments/mySegments.myStart"]), v(d[f"{prefix}/mySegments/mySegments.myEnd"]),
            ak.to_numpy(ak.fill_none(ak.pad_none(d[f"{prefix}/mySegments/mySegments.pid"], 2, clip=True), -1)))
ss, se, sp = seg("SimEvent"); rs, re_, rp = seg("RecoEvent")
np.savez(f"{O}/final_truth.npz", sim_start=ss, sim_end=se, sim_pid=sp, reco_start=rs, reco_end=re_, reco_pid=rp,
         eventId=t["EventInfo/eventId"].array(library="np"))
print("extracted", N, "events; sim pid", np.unique(sp, return_counts=True))
