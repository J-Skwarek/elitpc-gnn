"""PyTorch port of the existing TPCReco CNN (PythonAnalysis/ipynb/WAWTPC_ML.ipynb, getModel_1 = the architecture of the
saved model training/0100_2026_Mar_27_17_45_38.keras), trained on OUR samples so that CNN and GNN see the same events.

Faithful to the original:
  input  (256 strips, 512 cells, 3 planes) section-summed charge, divided by the event maximum (io_functions.generator)
  Conv2D(48, (16,32), groups=3, same, relu) -> MaxPool(16,32) -> Conv2D(48, (8,16), groups=3, same, relu) -> MaxPool(2)
  -> Conv2D(24, 2, groups=3, same, relu) -> Flatten -> 4 x Dense(16, relu, HeNormal, bias U(-1,1)) -> Dense(9)
  target [xVtx, xAlpha, xCarbon, yVtx, ..., zCarbon] in mm (utils.columnsXYZ), MSE loss, Adam lr 1e-3 with
  ExponentialDecay(5 * batches per epoch, 0.98), batch 32, up to 50 epochs, early stopping (patience 2) on validation.
Differences: PyTorch instead of Keras ('same' padding for even kernels pads one more on the right/bottom in both);
the 'Carbon' end is the 12C stop (16O events only, like the original two-prong sample).

  train_cnn.py --name cnn_v1 --prefix tg --files 0-23 --gpu 0
Same event split as train_gnn.py (crc32 of (file id, event)); files id = k + {tc: 0, tg: 100, g190: 200}.
"""
import os, sys, json, time, zlib, argparse, numpy as np, torch, torch.nn as nn
ap = argparse.ArgumentParser()
ap.add_argument("--name", required=True); ap.add_argument("--prefix", default="tg"); ap.add_argument("--files", default="0-23")
ap.add_argument("--gpu", type=int, default=0); ap.add_argument("--epochs", type=int, default=50); ap.add_argument("--batch", type=int, default=32)
ap.add_argument("--lr", type=float, default=1e-3); ap.add_argument("--patience", type=int, default=2)
ap.add_argument("--img", default="img")    # img = observed image (with noise for tg/tc), sig = true signal only
ap.add_argument("--eval_only", type=int, default=0)
a = ap.parse_args()
B = "/home/jovyan/TPCReco/claude_results/ml_gnn"
OUT = f"{B}/runs/{a.name}"; os.makedirs(OUT, exist_ok=True)
dev = torch.device(f"cuda:{a.gpu}" if torch.cuda.is_available() else "cpu")
torch.manual_seed(0); np.random.seed(0)
KOFF = {"tc": 0, "tg": 100, "g190": 200, "tgg": 300}
lo, hi = (int(x) for x in a.files.split("-"))
sys.path.insert(0, f"{B}/scripts")
import sp_study as ss     # geometric containment (ELITPC_GEOM selects the geometry)


def split_of(k, i):
    h = zlib.crc32(f"{k}_{i}".encode()) % 10
    return "test" if h == 0 else ("val" if h == 1 else "train")


# ---------------------------------------------------------------- events: 16O, all endpoints contained
IMG, rows = {}, {"train": [], "val": [], "test": []}
for k in range(lo, hi + 1):
    T = dict(np.load(f"{B}/lab/{a.prefix}_{k}_truth.npz"))
    IMG[k] = np.load(f"{B}/lab/{a.prefix}_{k}_{a.img}.npy", mmap_mode="r")
    for i in range(len(T["rt"])):
        if T["rt"][i] != 1:
            continue
        m = np.where(T["trk_ev"] == i)[0]
        if len(m) != 2:
            continue
        P = [T["vtx"][i], T["trk_stop"][m[0]], T["trk_stop"][m[1]]]
        if not all(ss.inside(p) for p in [*P, *T["trk_start"][m]]):
            continue
        y = np.stack(P, 1).reshape(-1).astype(np.float32)        # (3 coords, 3 points) -> x: Vtx, Alpha, Carbon; y...; z...
        rows[split_of(k + KOFF[a.prefix], i)].append((k, i, y))
print({s: len(r) for s, r in rows.items()}, flush=True)


def batch(R):
    x = np.stack([np.asarray(IMG[k][i], np.float32) for k, i, _ in R])          # (n, 3, 256, 512)
    x = np.clip(x, 0, None)
    x /= np.maximum(x.max(axis=(1, 2, 3), keepdims=True), 1e-6)
    return torch.from_numpy(x).to(dev), torch.from_numpy(np.stack([y for _, _, y in R])).to(dev)


class SameConv(nn.Module):
    """Keras padding='same' (stride 1): total padding k-1, the extra one on the right/bottom for even kernels."""
    def __init__(s, cin, cout, k, groups):
        super().__init__(); s.k = k if isinstance(k, tuple) else (k, k)
        s.conv = nn.Conv2d(cin, cout, s.k, groups=groups)
    def forward(s, x):
        kh, kw = s.k
        return s.conv(nn.functional.pad(x, ((kw - 1) // 2, kw // 2, (kh - 1) // 2, kh // 2)))


class CNN(nn.Module):
    def __init__(s):
        super().__init__()
        s.f = nn.Sequential(SameConv(3, 48, (16, 32), 3), nn.ReLU(), nn.MaxPool2d((16, 32)),
                            SameConv(48, 48, (8, 16), 3), nn.ReLU(), nn.MaxPool2d(2),
                            SameConv(48, 24, 2, 3), nn.ReLU(), nn.Flatten())
        n = 24 * (256 // 16 // 2) * (512 // 32 // 2)
        L = []
        for i in range(4):
            d = nn.Linear(n if i == 0 else 16, 16); nn.init.kaiming_normal_(d.weight); nn.init.uniform_(d.bias, -1, 1)
            L += [d, nn.ReLU()]
        s.d = nn.Sequential(*L, nn.Linear(16, 9))
    def forward(s, x):                       # x (n, 3, 256, 512): channels = planes, like the Keras channels_last input
        return s.d(s.f(x))


def run_eval(model, R):
    model.eval(); P = []
    with torch.no_grad():
        for j in range(0, len(R), 64):
            x, _ = batch(R[j:j + 64]); P.append(model(x).cpu().numpy())
    P = np.concatenate(P); Y = np.stack([y for _, _, y in R])
    return P, Y, float(((P - Y) ** 2).mean())


model = CNN().to(dev)
if not a.eval_only:
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    nb = len(rows["train"]) // a.batch
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda step: 0.98 ** (step / (5 * nb)))
    best, bad, log = 1e30, 0, open(f"{OUT}/log.jsonl", "w")
    json.dump(vars(a), open(f"{OUT}/args.json", "w"))
    for ep in range(a.epochs):
        model.train(); t0 = time.time(); perm = np.random.permutation(len(rows["train"])); tl = 0
        for j in range(nb):
            x, y = batch([rows["train"][q] for q in perm[j * a.batch:(j + 1) * a.batch]])
            loss = ((model(x) - y) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step(); sched.step(); tl += loss.item()
        _, _, vl = run_eval(model, rows["val"])
        log.write(json.dumps(dict(epoch=ep, train_mse=tl / nb, val_mse=vl, time=time.time() - t0)) + "\n"); log.flush()
        print(f"ep {ep} train {tl / nb:.2f} val {vl:.2f} {time.time() - t0:.0f}s", flush=True)
        if vl < best:
            best, bad = vl, 0; torch.save(model.state_dict(), f"{OUT}/best.pt")
        else:
            bad += 1
            if bad > a.patience:         # Keras EarlyStopping(patience=2): stop after 3 epochs without improvement
                break
model.load_state_dict(torch.load(f"{OUT}/best.pt", map_location=dev))
P, Y, mse = run_eval(model, rows["test"])
np.savez(f"{OUT}/test_events.npz", pred=P, true=Y, k=np.array([r[0] for r in rows["test"]]), i=np.array([r[1] for r in rows["test"]]))
print("test mse", mse)
