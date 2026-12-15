"""Second pass of quality features, targeted at the glitch types seen in the galleries (quality/gal_*.png).

  quality2.py mc|data <k> <out.npz>

  late_q        max deconvolved hit charge in cells >= 495 (track running out of the time window; thin tail
                streaks are ~tens of ADC, real tracks hundreds)
  late_cells    number of pixel hits in cells >= 495 that belong to clusters >= 3 strips wide
  pileup        1 if, in >= 2 planes, the significant clusters (>= 5 % of the plane charge) split into time
                groups separated by a gap of >= 25 cells (second track/event at a different time)
  streak_hits   pixel hits in "streak" clusters: <= 2 strips wide, >= 40 cells long, outside the main track's
                time range on that strip (slow-tail plateau after a large pulse)
  minor_hits    pixel hits in clusters carrying < 5 % of the plane charge (everything except the main track(s))
  minor_q       their charge fraction (sum over planes / total)
  thin_hits     minor-cluster hits in clusters <= 2 strips wide (fragments of slow-tail streaks along one strip)
  smear_hits    pixel hits in clusters with time extent <= 40 cells and strip extent >= 15 that carry < 3 %
                of the plane charge (residual signal-induced cross-talk smear across strips)
"""
import sys, os, numpy as np
from multiprocessing import Pool
from scipy import ndimage
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sp_tools as sp
import sp_study as ss

B = "/home/jovyan/TPCReco/claude_results/ml_gnn"


def feats(img):
    D, H = sp.hits(img)
    r = dict(late_q=0.0, late_cells=0, streak_hits=0, smear_hits=0, minor_hits=0, minor_q=0.0, thin_hits=0)
    qall = sum(h[2].sum() for h in H)
    split = 0
    for d in range(3):
        k, c, q = H[d]
        if not len(k):
            continue
        m = np.zeros((256, 512), bool); m[k, c] = True
        lab, n = ndimage.label(m, structure=np.ones((3, 3)))
        sl = ndimage.find_objects(lab)
        qc = ndimage.sum(D[d], lab, range(1, n + 1))
        tot = q.sum()
        groups = []
        for j, s in enumerate(sl):
            ws, wt = s[0].stop - s[0].start, s[1].stop - s[1].start
            if qc[j] < 0.05 * tot:
                nh = int((lab[s] == j + 1).sum()); r["minor_hits"] += nh; r["minor_q"] += qc[j] / max(qall, 1e-9)
                if ws <= 2:
                    r["thin_hits"] += nh
            if ws <= 2 and wt >= 40:
                r["streak_hits"] += int((lab[s] == j + 1).sum())
            elif wt <= 40 and ws >= 15 and qc[j] < 0.03 * tot:
                r["smear_hits"] += int((lab[s] == j + 1).sum())
            if ws >= 3 and s[1].stop > 495:
                r["late_cells"] += int((lab[s][:, 495 - s[1].start:] == j + 1).sum()) if s[1].start < 495 else int((lab[s] == j + 1).sum())
            if qc[j] >= 0.05 * tot and not (ws <= 2 and wt >= 40):
                groups.append((s[1].start, s[1].stop))
        late = c >= 495
        if late.any():
            r["late_q"] = max(r["late_q"], float(q[late].max()))
        groups.sort()
        if groups:
            hi = groups[0][1]
            for a, b in groups[1:]:
                if a - hi >= 25:
                    split += 1; break
                hi = max(hi, b)
    r["pileup"] = int(split >= 2)
    return r


def job(a):
    kind, k, i = a
    f = f"{B}/lab/tc_{k}_img.npy" if kind == "mc" else f"{ss.CR}/mcdata/data/img_{k}.npy"
    r = feats(np.asarray(np.load(f, mmap_mode="r")[i], float)); r["i"] = i
    return r


def main():
    kind, k, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    f = f"{B}/lab/tc_{k}_img.npy" if kind == "mc" else f"{ss.CR}/mcdata/data/img_{k}.npy"
    n = len(np.load(f, mmap_mode="r"))
    with Pool(int(os.environ.get("NPROC", "5"))) as p:
        R = p.map(job, [(kind, k, i) for i in range(n)], chunksize=4)
    np.savez(out, **{key: np.array([r[key] for r in R]) for key in R[0]})
    print("done", out, n)


if __name__ == "__main__":
    main()
