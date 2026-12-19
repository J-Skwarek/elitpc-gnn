"""Build unlabelled GNN graphs for inference (same construction as build_graphs.py, no truth needed).

  build_infer.py mc <c> <out.pkl>     mcdata/dig/PEventTPC_E9.78_c<c>_best_img.npy (1000 events; the SAME events that
                                      TPCReco reconstructed in mcdata/reco/E9.78_c<c>_best; independent of the training
                                      MC, which used seed + 1000)
  build_infer.py dig:<tag> <c> <out.pkl>  any digitized variant mcdata/dig/PEventTPC_<tag>_img.npy (c = chunk number)
  build_infer.py data <k> <out.pkl>   mcdata/data/img_<k>.npy (real alpha+C candidates of run 2022-08-22T22:03)
  build_infer.py npy:<path> 0 <out.pkl>  any (N,3,256,512) image file, e.g. npy:cnnref/final_img.npy (190 mbar CNN
                                      reference sample; run with ELITPC_GEOM=190); a .npz file must hold the
                                      array under the key "images"

Every event is kept; events that fail the graph cuts (< 50 SPs or < 6 hits in a plane) get g["skip"] = True and no
arrays, so the analysis can count them as GNN failures.
"""
import sys, os, pickle, numpy as np
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build_graphs as bg

from paths import CR
DUMMY = dict(trk_ev=np.array([0]), trk_pid=np.zeros(1, int), trk_stop=np.zeros((1, 3)), trk_start=np.zeros((1, 3)),
             hit_ev=np.array([-1]), hit_pos=np.zeros((1, 3)), hit_trk=np.zeros(1, int), rt=np.zeros(1, int),
             vtx=np.zeros((1, 3)))
I = None


def one(i):
    img = np.asarray(I[i], float)
    try:
        g = bg.build(img, np.full(img.shape, -1, np.int8), DUMMY, 0)
    except IndexError:            # a plane without any hit
        return dict(skip=True, src=(SRC, K, i), n_sp=0)
    if len(g["s_xyz"]) < 50 or min(np.bincount(g["h_plane"], minlength=3)) < 6:
        return dict(skip=True, src=(SRC, K, i), n_sp=len(g["s_xyz"]))
    g["contained"] = True
    g["skip"] = False; g["src"] = (SRC, K, i)
    return g


if __name__ == "__main__":
    SRC, K, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    if SRC.startswith("npy:"):
        path = SRC[4:]
    elif SRC.startswith("dig:"):            # any digitized MC variant, e.g. dig:E9.85_c0_best
        path = f"{CR}/mcdata/dig/PEventTPC_{SRC[4:]}_img.npy"
    else:
        path = f"{CR}/mcdata/dig/PEventTPC_E9.78_c{K}_best_img.npy" if SRC == "mc" else f"{CR}/mcdata/data/img_{K}.npy"
    I = np.load(path)["images"] if path.endswith(".npz") else np.load(path, mmap_mode="r")
    with Pool(int(os.environ.get("NPROC", 4))) as p:
        res = p.map(one, range(len(I)), chunksize=4)
    pickle.dump(res, open(out, "wb"), protocol=4)
    print("done", out, sum(not r["skip"] for r in res), "of", len(res))
