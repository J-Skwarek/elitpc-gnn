"""Truth-free resolution checks (data), validated on MC: neither algorithm is the reference.

For 16O(g,a)12C events (tagged 16O by BOTH algorithms):
  1. Egamma from the alpha alone: alpha energy from its length (E(R) from MC truth, Geant4 v1 sample) and its angle to
     the beam (photon along -x), two-body kinematics (Q = -7.162 MeV). The beam is ~mono-energetic, so the width of
     the Egamma peak is a resolution measure (length and direction together); it must also not depend on the angle.
  2. Transverse momentum balance: |p_alpha,perp + p_C,perp| (perpendicular to the beam), with E_C from the 12C length.
  3. Beam spot: the vertex y distribution (beam along x; z is the drift coordinate with a per-event trigger offset).
  4. Alpha length vs cos theta_beam: scatter around a free 4th-order fit of the same algorithm.
Widths are robust (0.7413 IQR); 'tail' = fraction more than 3 robust sigma from the median.

  data_checks.py <gnn_run>    -> prints MC (truth / TPCReco / GNN, E9.78 best) and data (TPCReco / GNN) tables
"""
import sys, glob, numpy as np
sys.path.insert(0, "/home/jovyan/TPCReco/claude_results/ml_gnn/scripts")
import compare_lib as L
B = "/home/jovyan/TPCReco/claude_results/ml_gnn"
M_A, M_C, Q = 3727.379, 11174.862, -7.162
rob = lambda x: 0.7413 * np.subtract(*np.nanpercentile(x, [75, 25]))


def e_of_r_table(pid):
    """median kinetic energy vs straight start-stop distance, from the Geant4 v1 truth (contained tracks)."""
    R, E = [], []
    for f in sorted(glob.glob(f"{B}/lab/tgg_*_truth.npz"))[:8]:
        t = np.load(f)
        inside = np.array([L.ss.inside(a) and L.ss.inside(b) for a, b in zip(t["trk_start"], t["trk_stop"])])
        m = (t["trk_pid"] == pid) & inside           # trk_contained is always False without TrackTruncator
        R.append(np.linalg.norm(t["trk_stop"][m] - t["trk_start"][m], axis=1)); E.append(t["trk_E"][m])
    R, E = np.concatenate(R), np.concatenate(E)
    edges = np.quantile(R, np.linspace(0, 1, 41))
    c = np.digitize(R, edges[1:-1])
    r = np.array([np.median(R[c == i]) for i in range(40)]); e = np.array([np.median(E[c == i]) for i in range(40)])
    return r, np.maximum.accumulate(e)


RA, EA = e_of_r_table(1)
RC, EC = e_of_r_table(2)


def solve_eg(Ea, cosb):
    """photon energy from the alpha kinetic energy and cos(angle to the photon direction), non-relativistic recoil:
    Eg + Q = Ea + (Eg^2 + pa^2 - 2 Eg pa cos) / (2 M_C)  ->  a Eg^2 + b Eg + c = 0, root closest to 10 MeV"""
    pa = np.sqrt(2 * M_A * Ea)
    a = -1 / (2 * M_C); b = 1 + pa * cosb / M_C; c = Q - Ea - pa ** 2 / (2 * M_C)
    r1 = (-b + np.sqrt(np.maximum(b * b - 4 * a * c, 0))) / (2 * a)
    r2 = (-b - np.sqrt(np.maximum(b * b - 4 * a * c, 0))) / (2 * a)
    return np.where(np.abs(r1 - 10) < np.abs(r2 - 10), r1, r2)


def metrics(v, ae, ce):
    da, dc = ae - v, ce - v
    La, Lc = np.linalg.norm(da, axis=1), np.linalg.norm(dc, axis=1)
    ua, uc = da / La[:, None], dc / Lc[:, None]
    cosb = -ua[:, 0]                                           # photon along -x
    Ea = np.interp(La, RA, EA); Ec = np.interp(Lc, RC, EC)
    eg = solve_eg(Ea, cosb)
    pa, pc = np.sqrt(2 * M_A * Ea)[:, None] * ua, np.sqrt(2 * M_C * Ec)[:, None] * uc
    ptr = np.linalg.norm((pa + pc)[:, 1:], axis=1)             # perpendicular to the beam (x)
    return dict(La=La, cos=-cosb, eg=eg, ptr=ptr, vy=v[:, 1])


def summary(name, d, sel):
    eg = d["eg"][sel]; md = np.nanmedian(eg); s = rob(eg)
    p = np.polyfit(d["cos"][sel], d["La"][sel], 4); band = d["La"][sel] - np.polyval(p, d["cos"][sel])
    lo = sel & (d["cos"] < -0.5); hi = sel & (d["cos"] > 0.5)
    return dict(algo=name, N=int(sel.sum()), Eg_median=md, Eg_sig_rob=s, Eg_tail=np.mean(np.abs(eg - md) > 3 * s),
                Eg_fwd_minus_bwd=np.nanmedian(d["eg"][hi]) - np.nanmedian(d["eg"][lo]),
                ptr_median=np.nanmedian(d["ptr"][sel]), vy_sig_rob=rob(d["vy"][sel]),
                band_sig_rob=rob(band), band_tail=np.mean(np.abs(band) > 3 * rob(band)))


def run(gnn_run):
    import pandas as pd
    out = []
    M = L.mc(run=gnn_run)
    o16 = (M["rt"] == 1) & M["cont"] & np.isfinite(M["g_vtx"][:, 0]) & np.isfinite(M["r_vtx"][:, 0])
    for name, a in (("MC truth", "t"), ("MC TPCReco", "r"), ("MC GNN", "g")):
        out.append(summary(name, metrics(M[a + "_vtx"], M[a + "_aend"], M[a + "_cend"]), o16))
    D = L.data(run=gnn_run)
    ok = D["keep"] & np.isfinite(D["g_vtx"][:, 0])
    tag = ok & (D["r_alphaRange"] >= 49) & (D["g_sp_cls_frac"][:, 2] < 0.2)       # 16O for both algorithms
    for name, a in (("data TPCReco", "r"), ("data GNN", "g")):
        out.append(summary(name, metrics(D[a + "_vtx"], D[a + "_aend"], D[a + "_cend"]), tag))
    T = pd.DataFrame(out).set_index("algo")
    n8 = (D["g_sp_cls_frac"][:, 2] >= 0.2)[ok].mean(); n8r = (D["r_alphaRange"] < 49)[ok].mean()
    return T, dict(data_events=int(ok.sum()), tagged_16O_both=int(tag.sum()), frac_8Be_GNN=n8, frac_8Be_TPCReco=n8r)


if __name__ == "__main__":
    import pandas as pd
    pd.set_option("display.width", 250)
    T, info = run(sys.argv[1] if len(sys.argv) > 1 else "v0_mirror")
    print(T.round(3).to_string()); print(info)
