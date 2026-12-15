"""Memory benchmark of a NuGraph2-style hybrid GNN (CPU; activations ~ GPU activations, same dtype).

  mem_bench.py <n_hit> <deg_planar> <n_sp> <k_spsp> <hidden> <n_iter> <batch> [ckpt] [amp]

Model per iteration (all edge messages are MLPs on concatenated endpoint features, with a sigmoid attention gate,
as in NuGraph2's planar/nexus convolutions):
  planar:  hit -> hit along planar edges (deg_planar per hit)
  up:      hit -> SP (3 edges per SP)
  sp-sp:   SP -> SP kNN in 3D (k_spsp per SP; 0 = off)
  down:    SP -> hit (3 edges per SP)
Heads: hit semantics (4), SP ghost (1), SP offsets (6).  Random graph with the given sizes (memory depends on sizes,
not on connectivity).  Prints peak RSS increase over the idle process (MB) and fwd+bwd time.
"""
import sys, time, resource, torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

n_hit, deg, n_sp, k_sp, H, n_iter, batch = (int(x) for x in sys.argv[1:8])
ckpt = len(sys.argv) > 8 and sys.argv[8] == "1"
amp = len(sys.argv) > 9 and sys.argv[9] == "1"
torch.set_num_threads(4)
torch.manual_seed(0)


def mlp(i, o):
    return nn.Sequential(nn.Linear(i, o), nn.SiLU(), nn.Linear(o, o))


class EdgeConv(nn.Module):
    def __init__(s, h):
        super().__init__(); s.msg = mlp(2 * h, h); s.gate = nn.Linear(2 * h, 1); s.upd = mlp(2 * h, h)

    def forward(s, xs, xd, e, nd):
        z = torch.cat([xs[e[0]], xd[e[1]]], 1)
        m = s.msg(z) * torch.sigmoid(s.gate(z))
        agg = torch.zeros(nd, m.shape[1], dtype=m.dtype).index_add_(0, e[1], m)
        return xd + s.upd(torch.cat([xd, agg], 1))


class Net(nn.Module):
    def __init__(s, h):
        super().__init__()
        s.ehit, s.esp = nn.Linear(6, h), nn.Linear(8, h)
        s.it = nn.ModuleList([nn.ModuleDict(dict(pl=EdgeConv(h), up=EdgeConv(h), ss=EdgeConv(h), dn=EdgeConv(h))) for _ in range(n_iter)])
        s.hsem, s.hghost, s.hoff = nn.Linear(h, 4), nn.Linear(h, 1), nn.Linear(h, 6)

    def step(s, blk, xh, xs, ep, eu, es, ed):
        xh = blk["pl"](xh, xh, ep, xh.shape[0])
        xs = blk["up"](xh, xs, eu, xs.shape[0])
        if es is not None:
            xs = blk["ss"](xs, xs, es, xs.shape[0])
        xh = blk["dn"](xs, xh, ed, xh.shape[0])
        return xh, xs

    def forward(s, fh, fs, ep, eu, es, ed):
        xh, xs = s.ehit(fh), s.esp(fs)
        for blk in s.it:
            if ckpt:
                xh, xs = checkpoint(s.step, blk, xh, xs, ep, eu, es, ed, use_reentrant=False)
            else:
                xh, xs = s.step(blk, xh, xs, ep, eu, es, ed)
        return s.hsem(xh), s.hghost(xs), s.hoff(xs)


Nh, Ns = n_hit * batch, n_sp * batch
fh, fs = torch.randn(Nh, 6), torch.randn(Ns, 8)
ep = torch.randint(0, Nh, (2, Nh * deg))
hit_of_sp = torch.randint(0, Nh, (Ns * 3,)); sp_idx = torch.arange(Ns).repeat_interleave(3)
eu = torch.stack([hit_of_sp, sp_idx]); ed = torch.stack([sp_idx, hit_of_sp])
es = torch.randint(0, Ns, (2, Ns * k_sp)) if k_sp else None
net = Net(H)
opt = torch.optim.Adam(net.parameters(), 1e-3)
base = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
t0 = time.time()
for _ in range(2):
    opt.zero_grad()
    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=amp):
        a, b, c = net(fh, fs, ep, eu, es, ed)
        loss = a.float().square().mean() + b.float().square().mean() + c.float().square().mean()
    loss.backward(); opt.step()
dt = (time.time() - t0) / 2
peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
npar = sum(p.numel() for p in net.parameters())
E = Nh * deg + 6 * Ns + Ns * k_sp
print(f"RESULT n_hit={n_hit} deg={deg} n_sp={n_sp} k_sp={k_sp} H={H} iter={n_iter} batch={batch} ckpt={int(ckpt)} amp={int(amp)} "
      f"edges={E} params={npar} peakMB={peak - base:.0f} time_s={dt:.2f}")
