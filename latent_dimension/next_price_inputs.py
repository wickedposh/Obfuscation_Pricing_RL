"""Does hazard help predict the next price beyond price itself? (arg: sim 0-2)"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); DATA = os.path.join(HERE, "data")
sys.path.insert(0, os.path.dirname(HERE))
import sys, numpy as np, torch
torch.set_num_threads(1)
from world_model_dim import fit
s=int(sys.argv[1])
d=np.load(f"{DATA}/d{s}.npy").astype(np.float32)[2000:]
x,h,a=d[:-1,1:2],d[:-1,2:3],d[:-1,3:4]; y=d[1:,1:2]
pers=np.mean((y-x)**2)/np.var(y)
out=[pers]
for X,k in ((x,1),(h,1),(np.hstack([x,h]),1),(np.hstack([x,h]),2)):
    out.append(np.mean([fit(X,a,y,k,seed=q) for q in (0,1)]))
print(s," ".join(f"{v:.4f}" for v in out),flush=True)
