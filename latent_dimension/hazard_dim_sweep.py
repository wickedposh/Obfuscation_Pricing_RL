"""Latent-dimension sweep with hazard derivatives as input: encoder(features) -> z in R^d, predictor(z, action).
Inputs are features at time t plus the action a_t; targets: next price, next 10 prices.
Train sims 0-2, choose epoch on sim 3, test on sim 4; mean over 3 training seeds."""
import os, numpy as np, torch, torch.nn as nn
torch.set_num_threads(2)
DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
D = [np.load(f"{DATA}/d{s}.npy").astype(np.float32)[2000:] for s in range(5)]
B = [np.load(f"{DATA}/b{s}.npy")[2000:] for s in range(5)]

def hazard_curve(A):                       # same finite difference as ProducerBelief.hazard_at
    h = np.zeros_like(A); h[:, 1:] = np.maximum(A[:, :-1] - A[:, 1:], 1e-6) / np.maximum(A[:, 1:], 1e-6)
    return h

def build(d, b, H):
    t = np.arange(20, len(d) - H); x = d[:, 1]; i = np.clip(x[t].astype(int), 2, 148)[:, None]
    hc = hazard_curve(b[t]); at = lambda k: np.take_along_axis(hc, i + k, 1)[:, 0]
    h0 = at(0); h1 = (at(1) - at(-1)) / 2; h2 = at(1) - 2 * h0 + at(-1)
    feats = {"x,h": np.stack([x[t], d[t, 2]], 1),
             "x,h,h'": np.stack([x[t], d[t, 2], h1], 1),
             "x,h,h',h''": np.stack([x[t], d[t, 2], h1, h2], 1),
             "full belief": b[t]}
    Y = np.stack([x[t + k] for k in range(1, H + 1)], 1)
    return feats, d[t, 3:4], Y

def mlp(n, o, w=128): return nn.Sequential(nn.Linear(n, w), nn.ReLU(), nn.Linear(w, w), nn.ReLU(), nn.Linear(w, o))

class WM(nn.Module):
    def __init__(s, n, d, o):
        super().__init__(); s.d = d; s.e = mlp(n, d) if d else None
        s.u = nn.Sequential(nn.Linear(1, 4), nn.ReLU()); s.p = mlp(d + 4, o)
    def forward(s, x, a):
        u = s.u(a); return s.p(torch.cat([s.e(x), u], 1) if s.d else u)

for H in (1, 10):
    built = [build(d, b, H) for d, b in zip(D, B)]
    def norm(get):
        tr = np.concatenate([get(b) for b in built[:3]]); m, s = tr.mean(0), tr.std(0) + 1e-6
        return [torch.tensor(((v - m) / s).astype(np.float32)) for v in (tr, get(built[3]), get(built[4]))]
    A, Y = norm(lambda b: b[1]), norm(lambda b: b[2])
    for name in ("x,h", "x,h,h',h''"):
        X = norm(lambda b: b[0][name])
        for d in (0, 1, 2, 3, 4):
            res = []
            for seed in range(3):
                torch.manual_seed(seed); net = WM(X[0].shape[1], d, H); opt = torch.optim.Adam(net.parameters(), 1e-3); best = (9, 9)
                f = lambda i, j=slice(None): net(X[i][j], A[i][j])
                for ep in range(30):
                    p = torch.randperm(len(Y[0]))
                    for k in range(0, len(p), 512):
                        j = p[k:k + 512]; opt.zero_grad(); ((f(0, j) - Y[0][j]) ** 2).mean().backward(); opt.step()
                    with torch.no_grad():
                        v = ((f(1) - Y[1]) ** 2).mean().item()
                        if v < best[0]: best = (v, ((f(2) - Y[2]) ** 2).mean().item())
                res.append(best[1])
            print(f"next {H:2d}  input {name:11s} d={d} test={np.mean(res):.4f} sd={np.std(res):.4f}", flush=True)
