"""TPCReco-style event display: raw charge in strip vs time cell per U/V/W projection (ROOT kBird palette, empty bins
white, as in the TPCReco GUI), with reconstructed / true vertex and track ends projected onto each plane.

    import event_display_tpc as EDT
    EDT.show(img, geom, points, title, out=None, zoom=True)
      img     (3, 256, 512) raw ADC [plane, strip, time cell] (gnn_datasets.image_of)
      geom    "130" or "190" (strip and cell geometry, deco_usecases/geometry_<geom>mbar.npz)
      points  {label: dict(v=xyz, a=xyz, c=xyz, b=[xyz, ...], color=..., marker=..., shift_cells=7.7)}
              a: alpha end (solid line from v), c: 12C end (dashed), b: ends of the two alphas from 8Be
              (12C(g,a)8Be -> 3 alpha; dotted lines, diamonds). Missing / NaN points are skipped.
              coordinates in mm; shift_cells is added to the time cell: the raw image is delayed by the AGET response
              (7.7 cells) with respect to the truth frame used by the GNN and the MC truth. TPCReco works on the raw image
              (its points are already in that frame: shift 0; gnn_datasets subtracts 1.54 mm at 130 mbar, so use 7.7 there).
"""
import os, sys, numpy as np, matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from mpl_toolkits.axes_grid1 import make_axes_locatable
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paths
# ROOT kBird palette (TColor::SetPalette(kBird), the ROOT 6 default used by TPCReco's colz plots)
_ST = [0.0, 0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 1.0]
_R = [0.2082, 0.0592, 0.0780, 0.0232, 0.1802, 0.5301, 0.8186, 0.9956, 0.9764]
_G = [0.1664, 0.3599, 0.5041, 0.6419, 0.7178, 0.7492, 0.7328, 0.7862, 0.9832]
_B = [0.5293, 0.8684, 0.8385, 0.7914, 0.6425, 0.4662, 0.3499, 0.1968, 0.0539]
KBIRD = LinearSegmentedColormap("kBird", {c: [(s, v, v) for s, v in zip(_ST, a)] for c, a in (("red", _R), ("green", _G), ("blue", _B))})
KBIRD.set_bad("white"); KBIRD.set_under("white")
_GEOM = {}


def geometry(geom):
    if geom not in _GEOM:
        G = np.load(paths.geometry(geom))
        _GEOM[geom] = (G["strip_pos"], G["pitch_vec"], G["z_of_cell"])
    return _GEOM[geom]


def to_strip_cell(P, geom, shift_cells=7.7):
    """xyz [mm] -> (fractional strip number per plane (3,), fractional time cell)."""
    POS, PV, ZC = geometry(geom)
    s = []
    for d in range(3):
        u = PV[d] @ P[:2]
        s.append(1 + (u - POS[d][1]) / (POS[d][2] - POS[d][1]))
    return np.array(s), (P[2] - ZC[0]) / (ZC[1] - ZC[0]) + shift_cells


def show(img, geom, points, title="", out=None, zoom=True, thr_sigma=5.0, axes=None):
    """thr_sigma: bins below thr_sigma x noise RMS (per projection) are white. Default 5: the slow tail of the AGET
    response (1-2 % of the peak, 50-80 time cells after each pulse) sits at ~3 sigma next to tracks and would show
    as broken horizontal bars. thr_sigma=0: all positive bins (ROOT colz style; noise and tails visible)."""
    img = np.asarray(img, float)
    if axes is None:
        fig, axes = plt.subplots(1, 3, figsize=(26, 6.5), layout="constrained")
    else:
        fig = axes[0].figure
    for d, name in enumerate("UVW"):
        a = axes[d]; im = img[d]
        POS = geometry(geom)[0]
        nz = im[np.isfinite(POS[d])].ravel()                                 # noise level from the existing strips
        sig = 1.4826 * np.median(np.abs(nz - np.median(nz))) + 1e-6
        if np.mean(im > max(thr_sigma, 3) * sig) > 0.2:                     # noiseless MC: everything is signal
            sig = 1e-6
        cut = max(thr_sigma * sig, 1e-6)
        show_ = np.where(im > cut, im, np.nan)                               # empty / noise-level bins white, like colz
        h = a.pcolormesh(np.arange(img.shape[2] + 1) - 0.5, np.arange(img.shape[1] + 1) - 0.5, show_, cmap=KBIRD,
                         vmin=cut, shading="flat", rasterized=True)
        fig.colorbar(h, ax=a, pad=0.01, fraction=0.05).set_label("charge [ADC]", fontsize=10)
        a.set_xlabel("time cell"); a.set_ylabel(f"{name} strip"); a.set_title(f"{name} projection")
        if zoom:
            ys, xs = np.where(im > max(6 * sig, 0.05 * np.nanmax(im)))
            if len(xs):
                a.set_xlim(xs.min() - 15, xs.max() + 15); a.set_ylim(ys.min() - 8, ys.max() + 8)
        for lab, p in points.items():
            V, A, C = (p.get(k) for k in ("v", "a", "c"))
            sh = p.get("shift_cells", 7.7); col = p.get("color", "r"); mk = p.get("marker", "o")
            pts = {}
            for k, P in (("v", V), ("a", A), ("c", C)):
                if P is not None and np.all(np.isfinite(P)):
                    s, t = to_strip_cell(np.asarray(P, float), geom, sh); pts[k] = (t, s[d])
            B = [q for q in (p.get("b") if p.get("b") is not None else []) if np.all(np.isfinite(q))]
            for i, q in enumerate(B):
                s_, t_ = to_strip_cell(np.asarray(q, float), geom, sh); pts[f"b{i}"] = (t_, s_[d])
            if "v" in pts:
                for k, ls in [("a", "-"), ("c", "--")] + [(f"b{i}", ":") for i in range(len(B))]:   # vertex -> end
                    if k in pts:
                        a.plot([pts["v"][0], pts[k][0]], [pts["v"][1], pts[k][1]], ls, color=col, lw=1.8, alpha=0.9)
            for i in range(len(B)):
                a.plot(*pts[f"b{i}"], marker="D" if mk != "x" else "+", ms=8, color=col, mec="k" if mk != "x" else col,
                       mew=1.0, ls="none", label=f"{lab}: ⁸Be α ends" if (d == 0 and i == 0) else None)
            for k, ms, mkk in (("v", 13, "*"), ("a", 10, mk), ("c", 10, mk)):
                if k in pts:
                    a.plot(*pts[k], marker=mkk, ms=ms, color=col, mec="k" if mk != "x" else col, mew=1.0, ls="none",
                           label=(f"{lab}: vertex" if k == "v" else f"{lab}: α end" if k == "a" else f"{lab}: ¹²C end") if d == 0 else None,
                           fillstyle="full" if k != "c" else "none")
    axes[0].legend(fontsize=10, loc="best")
    if title:
        fig.suptitle(title, fontsize=15)
    if out:
        fig.savefig(out, dpi=90, bbox_inches="tight")
    return fig
