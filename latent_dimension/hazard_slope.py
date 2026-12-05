"""Does the slope of the hazard rate (h') close the gap between (x, h) and the full belief?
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

for H in (1, 10):
    built = [build(d, b, H) for d, b in zip(D, B)]
    def norm(get):
        tr = np.concatenate([get(b) for b in built[:3]]); m, s = tr.mean(0), tr.std(0) + 1e-6
        return [torch.tensor(((v - m) / s).astype(np.float32)) for v in (tr, get(built[3]), get(built[4]))]
    A, Y = norm(lambda b: b[1]), norm(lambda b: b[2])
    for name in built[0][0]:
        X = norm(lambda b: b[0][name]); res = []
        for seed in range(3):
            torch.manual_seed(seed); net = mlp(X[0].shape[1] + 1, H); opt = torch.optim.Adam(net.parameters(), 1e-3); best = (9, 9)
            f = lambda i, j=slice(None): net(torch.cat([X[i][j], A[i][j]], 1))
            for ep in range(30):
                p = torch.randperm(len(Y[0]))
                for k in range(0, len(p), 512):
                    j = p[k:k + 512]; opt.zero_grad(); ((f(0, j) - Y[0][j]) ** 2).mean().backward(); opt.step()
                with torch.no_grad():
                    v = ((f(1) - Y[1]) ** 2).mean().item()
                    if v < best[0]: best = (v, ((f(2) - Y[2]) ** 2).mean().item())
            res.append(best[1])
        print(f"next {H:2d} price(s)  from {name:12s} test={np.mean(res):.4f} sd={np.std(res):.4f}", flush=True)
