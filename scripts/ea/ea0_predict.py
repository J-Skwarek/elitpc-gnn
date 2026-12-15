"""ea0: v1_geant predictions with per-hit output + graph statistics -> error_analysis/pred_<sample>.pkl
(Geant4 130 mbar test split with its 4 noise variants, toy E9.78 'best' + TPCReco, data + TPCReco)."""
import sys, os, pickle, numpy as np
B = "/home/jovyan/TPCReco/claude_results/ml_gnn"; sys.path.insert(0, f"{B}/scripts")
import gnn_model as gm, gnn_datasets as gd
model, args = gm.load_model(os.environ.get("RUN", "v1_geant"), "best", os.environ.get("DEVICE", "cuda:1"))
for name, ds in (("geant_test", dict(name="geant_test_all", graphs=["graphs_v1g/g_*_[0-3].pkl"], geom="130", split="test", truth="graph")),
                 ("toy_E9.78", "toy130_E9.78"), ("data", "data130")):
    G, meta = gd.load_graphs(ds)
    P = gm.predict(model, G, hits=True)
    P["g_nhit"] = np.array([len(g["h_u"]) if "h_u" in g else 0 for g in G])
    P["g_qhit_med"] = np.array([np.median(g["h_q"]) if "h_u" in g else np.nan for g in G])
    P["g_npix_mean"] = np.array([np.mean(g["h_npix"]) if "h_u" in g else np.nan for g in G])
    P["g_qplane"] = np.array([[np.clip(g["h_q"][g["h_plane"] == p], 0, None).sum() for p in range(3)] if "h_u" in g else [np.nan] * 3 for g in G])
    P["variant"] = np.array([int(g["src"][2]) if name == "geant_test" else 0 for g in G])   # src = (file id, event, noise variant)
    P["T"] = gd.truth_and_reco(meta, P)
    pickle.dump(P, open(f"{B}/error_analysis/pred_{name}.pkl", "wb"), protocol=4)
    print("predicted", name, len(G), flush=True)
