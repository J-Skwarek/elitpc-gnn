"""Reader for TPCReco makeTrackTree output (TrackTree_*.root, tree trackTree, branch track), used to compare the GNN
with TPCReco on the same events. (Trimmed from the deconvolution study module of the same name: only load().)"""
import numpy as np


def load(path, ids=None):
    """all leaves of the track branch as float arrays, sorted by eventId; ids: keep only these eventIds."""
    import uproot
    a = uproot.open(path)["trackTree"]["track"].array(library="np")
    d = {n: np.asarray(a[n], float) for n in a.dtype.names}
    o = np.argsort(d["eventId"], kind="stable"); d = {k: v[o] for k, v in d.items()}
    if ids is not None:
        keep = np.isin(d["eventId"], ids); d = {k: v[keep] for k, v in d.items()}
    return d
