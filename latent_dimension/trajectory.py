"""Latent dimension when the target is a trajectory, not one number.
State: last L pairs (x,h). Action: a_t only (future accept rates would leak future prices).
Train sims 0-2, pick epoch on sim 3, report on sim 4 (no overlapping-window leakage).
Usage: trajectory.py L task input   task: x1 x10 x20 xh1 xh10   input: x h xh"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); DATA = os.path.join(HERE, "data")
sys.path.insert(0, os.path.dirname(HERE))

import sys, numpy as np, torch, torch.nn as nn
torch.set_num_threads(1)
L=int(sys.argv[1]); task=sys.argv[2]; inp=sys.argv[3]; COL={'x':[1],'h':[2],'xh':[1,2]}[inp]
D=[np.load(f"{DATA}/d{s}.npy").astype(np.float32)[2000:] for s in range(5)]
def build(d):
    x,h,a=d[:,1],d[:,2],d[:,3]; H={"x1":1,"x10":10,"x20":20,"xh1":1,"xh10":10}[task]
    t=np.arange(L-1,len(d)-H)
    X=np.stack([d[t-k][:,COL] for k in range(L)],1).reshape(len(t),-1)
    Y=np.stack([x[t+k] for k in range(1,H+1)],1)
    if task.startswith("xh"): Y=np.hstack([Y,np.stack([h[t+k] for k in range(1,H+1)],1)])
    return X,a[t][:,None],Y
B=[build(d) for d in D]
tr=[np.concatenate([b[i] for b in B[:3]]) for i in range(3)]
mu=[v.mean(0) for v in tr]; sd=[v.std(0)+1e-8 for v in tr]
T=lambda b:[torch.tensor((v-m)/s) for v,m,s in zip(b,mu,sd)]
tr,va,te=T(tr),T(B[3]),T(B[4])
class M(nn.Module):
    def __init__(s,n,d,o,w=64):
        super().__init__(); s.d=d
        if d: s.e=nn.Sequential(nn.Linear(n,w),nn.ReLU(),nn.Linear(w,w),nn.ReLU(),nn.Linear(w,d))
        s.u=nn.Sequential(nn.Linear(1,4),nn.ReLU()); s.p=nn.Sequential(nn.Linear(d+4,w),nn.ReLU(),nn.Linear(w,w),nn.ReLU(),nn.Linear(w,o))
    def forward(s,x,a):
        u=s.u(a); return s.p(torch.cat([s.e(x),u],1) if s.d else u)
for d in (0,1,2,3,4,8):
    res=[]
    for seed in range(3):
        torch.manual_seed(seed); m=M(tr[0].shape[1],d,tr[2].shape[1]); o=torch.optim.Adam(m.parameters(),1e-3); best=(9,9)
        for ep in range(25):
            p=torch.randperm(len(tr[0]))
            for i in range(0,len(p),512):
                j=p[i:i+512]; o.zero_grad(); ((m(tr[0][j],tr[1][j])-tr[2][j])**2).mean().backward(); o.step()
            with torch.no_grad():
                v=((m(*va[:2])-va[2])**2).mean().item()
                if v<best[0]: best=(v,((m(*te[:2])-te[2])**2).mean().item())
        res.append(best[1])
    print(f"L={L:2d} {task:4s} in={inp:2s} d={d} test={np.mean(res):.4f} sd={np.std(res):.4f}",flush=True)
