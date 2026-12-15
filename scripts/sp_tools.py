"""Spacepoint (3-plane triplet) builder for ELITPC images.

Geometry (geometry_ELITPC_130mbar_1764Vdrift_25MHz, deco_usecases/geometry_130mbar.npz):
  strip coordinate u_d = pv_d . (x, y), pv_U = (0, 1), pv_V = (+0.866, -0.5), pv_W = (-0.866, -0.5)
  sum_d pv_d = 0  ->  every 3D point satisfies  u_U + u_V + u_W = 0  (the triplet condition)
  u_U = 98.25 - 1.5 (k-1),  u_V = -168.0 + 1.5 (k-1),  u_W = 168.75 - 1.5 (k-1)
  z = z_of_cell (0.2 mm per 40 ns cell at 1764 V), common to all planes.
Hits: pixels (strip, cell) of the deconvolved (232 ns -> 80 ns Gaussian) section-summed image above a per-plane
threshold, inside 8-connected clusters of >= MINPIX pixels.
Spacepoints: in each time cell, every (U, V) hit pair predicts u_W = -(u_U + u_V); every W hit of the same cell
with |u_U + u_V + u_W| <= TOL becomes a candidate.  (x, y) = least squares over the three planes = (2/3) PV^T u.
"""
import sys, numpy as np
from scipy import ndimage
CR = "/home/jovyan/TPCReco/claude_results"
sys.path.insert(0, CR); sys.path.insert(0, f"{CR}/diffzdep")
import dz_tools as dz

import os
# ELITPC_GEOM=190: 190 mbar / 3332 V (0.2584 mm per cell), the conditions of the CNN gun sample: no plane gains and
# MC charge units (x1, not the 5.21 ADC/unit of the 130 mbar data tuning), so the thresholds keep the same S/N
GEOM = os.environ.get("ELITPC_GEOM", "130")
G = dict(np.load(f"{CR}/deco_usecases/geometry_{GEOM}mbar.npz"))
POS, PV, ZC = G["strip_pos"], G["pitch_vec"], G["z_of_cell"]
NOISE_RMS = np.array([15.0, 12.4, 12.5])        # deconvolved, section-summed, measured on the data noise pool
THR = 4.5 * NOISE_RMS / (5.21 if GEOM == "190" else 1.0)
MINPIX = 5
TOL = 1.5                                         # mm, |u_U + u_V + u_W| (one pitch)
GAIN = np.array([0.877, 1.062, 1.061]) if GEOM == "130" else np.ones(3)   # relative plane gains (MC-vs-data fit)


CM = True   # per-time-cell common-mode subtraction (median over the existing strips of a plane)


def common_mode(img):
    """Signal-induced baseline shift seen in data during large (flat-track) signals: in the time cells of the
    track the whole plane is offset (e.g. +53 ADC median on U).  Subtract the median over the plane's strips per cell."""
    out = img.copy()
    for d in range(3):
        ok = ~np.isnan(POS[d])
        out[d][ok] -= np.median(img[d][ok], axis=0)[None, :]
    return out


def hits(img, deconvolve=True, thr=THR, minpix=MINPIX, cm=None):
    """img (3,256,512) -> deconvolved image D and list of per-plane hit arrays (strip, cell, q)."""
    img = np.where(np.isnan(POS)[..., None], 0.0, img)     # no signal on strip indices that do not exist
    if CM if cm is None else cm:
        img = common_mode(img)
    D = dz.deconv(img) if deconvolve else img
    out = []
    for d in range(3):
        m = D[d] > thr[d]
        lab, n = ndimage.label(m, structure=np.ones((3, 3)))
        if n:
            sz = ndimage.sum(m, lab, index=np.arange(1, n + 1))
            keep = np.zeros(n + 1, bool); keep[1:] = sz >= minpix
            m = keep[lab]
        k, c = np.nonzero(m)
        out.append((k, c, D[d][k, c]))
    return D, out


def spacepoints(H, tol=TOL):
    """H: per-plane (strip, cell, q).  Returns dict of arrays per candidate:
       x, y, z, cell, kU, kV, kW, qU, qV, qW, res (= u_U + u_V + u_W, mm)."""
    by = []
    for d in range(3):
        k, c, q = H[d]
        o = np.argsort(c, kind="stable")
        by.append((k[o], c[o], q[o]))
    cells = np.intersect1d(np.intersect1d(np.unique(by[0][1]), np.unique(by[1][1])), np.unique(by[2][1]))
    R = {k: [] for k in ("cell", "kU", "kV", "kW", "qU", "qV", "qW", "res")}
    for c in cells:
        sl = []
        for d in range(3):
            lo, hi = np.searchsorted(by[d][1], [c, c + 1])
            sl.append((by[d][0][lo:hi], by[d][2][lo:hi]))
        uU, uV, uW = (POS[d][sl[d][0]] for d in range(3))
        s = uU[:, None, None] + uV[None, :, None] + uW[None, None, :]
        iu, iv, iw = np.nonzero(np.abs(s) <= tol)
        if not len(iu):
            continue
        R["cell"].append(np.full(len(iu), c)); R["res"].append(s[iu, iv, iw])
        R["kU"].append(sl[0][0][iu]); R["kV"].append(sl[1][0][iv]); R["kW"].append(sl[2][0][iw])
        R["qU"].append(sl[0][1][iu]); R["qV"].append(sl[1][1][iv]); R["qW"].append(sl[2][1][iw])
    R = {k: (np.concatenate(v) if v else np.zeros(0)) for k, v in R.items()}
    for key in ("cell", "kU", "kV", "kW"):
        R[key] = R[key].astype(int)
    u = np.stack([POS[0][R["kU"]], POS[1][R["kV"]], POS[2][R["kW"]]], 1) if len(R["kU"]) else np.zeros((0, 3))
    xy = (2.0 / 3.0) * u @ PV
    R["x"], R["y"] = xy[:, 0], xy[:, 1]
    R["z"] = ZC[R["cell"]] if len(R["cell"]) else np.zeros(0)
    q = np.stack([R["qU"] / GAIN[0], R["qV"] / GAIN[1], R["qW"] / GAIN[2]], 1) if len(R["kU"]) else np.zeros((0, 3))
    R["qcons"] = q.std(1) / np.maximum(q.mean(1), 1e-9) if len(q) else np.zeros(0)   # relative charge spread
    return R


def seg_dist3(P, A, B):
    """Distance of points P (n,3) to segment A-B."""
    ab = B - A
    t = np.clip(((P - A) @ ab) / max(ab @ ab, 1e-9), 0, 1)
    return np.linalg.norm(P - (A + t[:, None] * ab), axis=1)
