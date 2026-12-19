"""(From the diffusion study; the GNN uses deconv(): AGET 232 ns -> 80 ns Gaussian deconvolution.)

Drift-distance dependent diffusion: segment-width estimator, data/MC loaders, calibration model.

Estimator (extends diffusion_tools.track_width to drift-distance bins)
  * image -> linear AGET deconvolution (analytic 232 ns kernel, 80 ns Gaussian target, zero delay), as in diffusion190.
  * per projection (U, V, W): the alpha track from the vertex V to the alpha end A (TPCReco reco in data, SimEvent truth
    in MC) is projected into (strip coordinate u [mm], drift coordinate z [mm]).  Track axis refined by a
    charge-weighted principal-axis fit of the pixels near the line.
  * the alpha track between SKIP_V mm after the vertex and SKIP_END mm before its end (Bragg peak) is cut into
    SEG mm long segments.  For each segment all pixels within BAND mm of the axis (including negative noise values)
    are histogrammed in perpendicular distance (0.25 mm bins, mean charge per pixel) and a Gaussian + constant is
    fitted: s2 = sigma_fit^2.
  * each segment carries its projection angle phi (0: along the strips, i.e. constant drift time -> width along the
    drift = sigma_L; 90 deg: along the drift -> width across the strips = sigma_T) and its drift coordinate relative to
    the vertex, dz [mm].  The physical drift distance is d = D_VTX + dz, with D_VTX = 98 mm (beam at Z = 0, GEM plane at
    the drift-cage Zmin = -98 mm).  The data are self-triggered by the GEM signal (TriggerSimulator in the MC), so the
    absolute time does not give d; only dz relative to the vertex on the beam line does.

Calibration model (median s2 in bins of phi and d):
    s2 = sin^2(phi) * (aT + bT * sigma_T^2(d)) + cos^2(phi) * (aL + bL * sigma_L^2(d)),
    sigma^2(d) = sigma0^2 + D^2 * d[cm]
(aT, bT, aL, bL) from constant-sigma MC; (sigma0_T^2, D_T^2, sigma0_L^2, D_L^2) linear in the data fit.
"""
import os, sys, numpy as np
from scipy.optimize import least_squares
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import deco_tools as dt_
from paths import geometry

PITCH = 1.5
D_VTX = 98.0                      # mm, vertex (beam) height above the GEM plane
SEG, SKIP_V, SKIP_END, BAND = 8.0, 4.0, 8.0, 6.0
SHIFT_CELLS = 7.7                 # AGET delay of the raw image (data reco vertex is from RAW) [cells]
VOLTS = (1764, 1568, 1372)
VDRIFT = {1764: 0.500, 1568: 0.445, 1372: 0.390}       # cm/us, geometry files (MAGBOLTZ)
EFIELD = {1764: 90.0, 1568: 80.0, 1372: 70.0}          # V/cm, geometry-file comments
H = {232: dt_.aget_response(232, 40.0), 365: dt_.aget_response(365, 40.0)}
K80 = dt_.make_kernel(H[232], dt_.target_shape("gauss", 80, centre=0))
_G = dict(np.load(geometry("130")))   # materialised: lazy NpzFile reads break in forked workers


class Geo:
    def __init__(self, volt):
        self.f = float(os.environ.get("VSCALE", "1"))   # drift-velocity scale (systematic; data only)
        self.v = VDRIFT[volt] * self.f
        self.cell = 0.4 * self.v                      # mm per 40 ns cell
        self.pos, self.pv = _G["strip_pos"], _G["pitch_vec"]
        self.z = _G["z_of_cell"] * self.v / 0.5       # z of the cell centres [mm]
        self.zmax = 51.2 * self.v / 0.5

    def proj(self, P, d, shift_cells=0.0):
        return np.array([self.pv[d] @ P[:2], P[2] - shift_cells * self.cell])

    def inside(self, P, m=3.0):
        ok = abs(P[2]) < self.zmax - m
        for d in range(3):
            u = self.pv[d] @ P[:2]
            ok &= (u > np.nanmin(self.pos[d]) + m) & (u < np.nanmax(self.pos[d]) - m)
        return bool(ok)


def fold(img, h):
    from scipy.fft import rfft, irfft
    n = 1024
    x = np.zeros(img.shape[:-1] + (n,)); x[..., :img.shape[-1]] = img
    return irfft(rfft(x, axis=-1) * rfft(h, n=n), n=n, axis=-1)[..., :img.shape[-1]]


def deconv(img):
    out = np.zeros_like(img)
    act = (np.abs(img) > 0).any(-1)
    out[act] = dt_.deconvolve(img[act], K80)
    return out


def _gfit(ctr, prof, w0):
    def res(p):
        a, mu, sg, c = p
        return a * np.exp(-0.5 * ((ctr - mu) / sg) ** 2) + c - prof
    pm = max(abs(prof.max()), 1e-6)
    try:
        g = least_squares(res, [prof.max(), 0.0, w0, 0.0],
                          bounds=([0, -2, 0.1, -pm], [10 * pm + 1, 2, 5, pm]))
        return g.x
    except Exception:
        return np.full(4, np.nan)


def segments(D, geo, V, A, shift_cells=0.0):
    """Rows [proj, phi, dz, s2, qline, k, L, amp, const] for every alpha segment in the 3 projections of the
    deconvolved image D (3, 256, 512)."""
    rows = []
    for d in range(3):
        v, a = geo.proj(V, d, shift_cells), geo.proj(A, d, shift_cells)
        L = np.linalg.norm(a - v)
        if L < SKIP_V + SEG + SKIP_END:
            continue
        u = (a - v) / L
        U, Z = np.meshgrid(geo.pos[d], geo.z, indexing="ij")
        ok = np.isfinite(U)
        X, Y, Q = U[ok] - v[0], Z[ok] - v[1], D[d][ok]
        s = X * u[0] + Y * u[1]; n_ = np.array([-u[1], u[0]]); p = X * n_[0] + Y * n_[1]
        sel = (s > SKIP_V) & (s < L - SKIP_END) & (np.abs(p) < BAND)
        # axis refinement: weighted PCA of the positive charge near the line
        w = np.clip(Q[sel], 0, None)
        if w.sum() <= 0:
            continue
        cx, cy = (w * X[sel]).sum() / w.sum(), (w * Y[sel]).sum() / w.sum()
        dx, dy = X[sel] - cx, Y[sel] - cy
        C = np.array([[(w * dx * dx).sum(), (w * dx * dy).sum()], [(w * dx * dy).sum(), (w * dy * dy).sum()]])
        ev, evec = np.linalg.eigh(C)
        u2 = evec[:, 1] * np.sign(evec[:, 1] @ u)
        if u2 @ u < np.cos(np.radians(10)):          # refinement went astray: keep the reco axis
            u2 = u
        n2 = np.array([-u2[1], u2[0]])
        s = (X - cx) * u2[0] + (Y - cy) * u2[1] + (cx * u[0] + cy * u[1])   # along, origin ~ vertex
        p = (X - cx) * n2[0] + (Y - cy) * n2[1]
        phi = np.arctan2(abs(u2[1]), abs(u2[0]))
        edges = np.arange(-BAND, BAND + 1e-9, 0.25); ctr = 0.5 * (edges[1:] + edges[:-1])
        nseg = int((L - SKIP_V - SKIP_END) // SEG)
        for k in range(nseg):
            s0 = SKIP_V + k * SEG
            m = (s >= s0) & (s < s0 + SEG) & (np.abs(p) < BAND)
            if m.sum() < 20:
                continue
            prof = np.histogram(p[m], edges, weights=Q[m])[0]; cnt = np.histogram(p[m], edges)[0]
            good = cnt > 0
            if good.sum() < 8:
                continue
            prof = prof[good] / cnt[good]
            g = _gfit(ctr[good], prof, 1.0)
            core = m & (np.abs(p) < 3.0)
            qline = Q[core].sum() / SEG
            dz = u2[1] * (s0 + SEG / 2)                # drift coordinate of the segment centre relative to the vertex
            rows.append([d, phi, dz, g[2] ** 2, qline, k, L, g[0], g[3]])
    return rows


# ------------------------------------------------------------------------------------------------- calibration
def design_cal(phi, sig2T, sig2L):
    s2, c2 = np.sin(phi) ** 2, np.cos(phi) ** 2
    return np.stack([s2, s2 * sig2T, c2, c2 * sig2L], 1)          # (aT, bT, aL, bL)


def design_data(phi, dcm, cal):
    """s2 - offsets = X @ (sigma0T^2, DT^2, sigma0L^2, DL^2)."""
    aT, bT, aL, bL = cal
    s2, c2 = np.sin(phi) ** 2, np.cos(phi) ** 2
    off = s2 * aT + c2 * aL
    X = np.stack([s2 * bT, s2 * bT * dcm, c2 * bL, c2 * bL * dcm], 1)
    return X, off


# phi > 75 deg is excluded: for tracks nearly along the drift the perpendicular coordinate samples only the strip
# positions (1.5 mm pitch), and the Gaussian fit to 4-5 points depends on the sub-strip position of the track
PHI_EDGES = np.radians([0, 12, 25, 38, 50, 62, 75])
D_EDGES = np.arange(40.0, 160.01, 10.0)       # mm


def binned(rows, dcol=None, min_n=15):
    """Median s2 per (phi, d) bin. rows: [ev, proj, phi, dz, s2, qline, ...] (ev prepended to segments() rows).
    Returns list of (phi_med, d_med_mm, median s2, n, idx-list)."""
    phi, d, s2 = rows[:, 2], D_VTX + rows[:, 3], rows[:, 4]
    out = []
    ip = np.digitize(phi, PHI_EDGES) - 1; idd = np.digitize(d, D_EDGES) - 1
    for i in range(len(PHI_EDGES) - 1):
        for j in range(len(D_EDGES) - 1):
            m = (ip == i) & (idd == j) & np.isfinite(s2)
            if m.sum() >= min_n:
                out.append((np.median(phi[m]), np.median(d[m]), np.median(s2[m]), int(m.sum()), np.where(m)[0]))
    return out


def fit_cal(tables):
    """tables: list of (rows, sigT, sigL) for constant-sigma MC.  Fit (aT, bT, aL, bL) on binned medians
    (weighted by sqrt(n))."""
    X, y, w = [], [], []
    for rows, sT, sL in tables:
        for ph, dd, med, n, _ in binned(rows):
            X.append(design_cal(np.array([ph]), sT ** 2, sL ** 2)[0]); y.append(med); w.append(np.sqrt(n))
    X, y, w = np.array(X), np.array(y), np.array(w)
    p, *_ = np.linalg.lstsq(X * w[:, None], y * w, rcond=None)
    return p, (X, y, w)


def fit_data(rows, cal):
    """Fit (sigma0T^2, DT^2, sigma0L^2, DL^2) to the binned medians of rows."""
    B = binned(rows)
    ph = np.array([b[0] for b in B]); dd = np.array([b[1] for b in B]) / 10.0
    med = np.array([b[2] for b in B]); w = np.sqrt([b[3] for b in B])
    X, off = design_data(ph, dd, cal)
    p, *_ = np.linalg.lstsq(X * w[:, None], (med - off) * w, rcond=None)
    return p, B


def bootstrap(rows, cal, nb=200, seed=1, by=0):
    """Bootstrap over events (column `by` must be the event index) of fit_data."""
    rng = np.random.default_rng(seed)
    ev = rows[:, by]; u = np.unique(ev); idx = {e: np.where(ev == e)[0] for e in u}
    P = []
    for _ in range(nb):
        pick = rng.choice(u, len(u))
        r = rows[np.concatenate([idx[e] for e in pick])]
        P.append(fit_data(r, cal)[0])
    return np.array(P)


def params(p):
    """(sigma0T, DT, sigma0L, DL) from (sigma0T^2, DT^2, sigma0L^2, DL^2); negative squares -> signed sqrt."""
    return np.sign(p) * np.sqrt(np.abs(p))
