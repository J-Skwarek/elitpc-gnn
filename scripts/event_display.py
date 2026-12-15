"""UVW event displays with GNN hit classes and GNN / TPCReco / truth endpoints.
  event_display.py <hits.npz> <out.png> <title> ev1 ev2 ...   (event indices of the npz)
Extra endpoint sets are read from the same row index of compare_lib.data() / test-set npz when available."""
import sys, numpy as np, matplotlib.pyplot as plt
sys.path.insert(0, "/home/jovyan/TPCReco/claude_results/ml_gnn/scripts")
import compare_lib as L
PV = np.array([[0.0, 1.0], [0.866025404, -0.5], [-0.866025404, -0.5]])
CC = ["0.75", "tab:red", "tab:blue", "tab:green"]; CN = ["noise", "α", "¹²C", "⁸Be α"]


def show(H, evs, pts, out, title, truth_cls=False):
    fig, ax = plt.subplots(len(evs), 3, figsize=(15, 3.6 * len(evs)), squeeze=False)
    for r, e in enumerate(evs):
        m = H["h_ev"] == e
        cls = H["h_cls"][m] if truth_cls else H["h_prob"][m].astype(float).argmax(1)
        for p in range(3):
            a = ax[r, p]; s = m.copy(); s[m] = H["h_plane"][m] == p
            c = (H["h_cls"][s] if truth_cls else H["h_prob"][s].astype(float).argmax(1))
            q = np.clip(H["h_q"][s].astype(float), 0, None)
            a.scatter(H["h_u"][s], H["h_z"][s], c=[CC[i] for i in c], s=4 + 30 * q / max(q.max(), 1), lw=0)
            for name, (mk, col, P3) in pts[r].items():
                for j, Pt in enumerate(P3):
                    if Pt is None or not np.all(np.isfinite(Pt)): continue
                    a.scatter(PV[p] @ Pt[:2], Pt[2], marker=mk, s=[90, 60, 60][j], facecolors="none" if mk == "o" else col,
                              edgecolors=col, lw=1.5, label=name if (j == 0 and p == 0) else None, zorder=5)
            a.set_xlabel("UVW"[p] + " [mm]"); a.set_ylabel("z [mm]") if p == 0 else None
        ax[r, 0].set_title(f"{title} event {e}", loc="left", fontsize=10)
        ax[r, 0].legend(fontsize=8, loc="best")
    h = [plt.Line2D([], [], ls="", marker="o", color=CC[i], label=CN[i]) for i in range(4)]
    fig.legend(handles=h, loc="upper right", title="truth hit class" if truth_cls else "GNN hit class")
    fig.tight_layout(); fig.savefig(out, dpi=90); plt.close(fig)
