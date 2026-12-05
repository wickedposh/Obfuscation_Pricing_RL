"""What does the latent carry about the producer belief?  arg: lat (belief explained by the latent) | ceil (full belief as input)"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); DATA = os.path.join(HERE, "data")
sys.path.insert(0, os.path.dirname(HERE))
import numpy as np, torch, torch.nn as nn, sys
torch.set_num_threads(2)
mode=sys.argv[1]; L=20; H=10
D=[np.load(f"{DATA}/d{s}.npy").astype(np.float32)[2000:] for s in range(5)]; Bf=[np.load(f"{DATA}/b{s}.npy")[2000:] for s in range(5)]
g=np.arange(151.); K=np.arange(-15,16)
def build(d,b):
    t=np.arange(L-1,len(d)-H); x=d[:,1]
    hist=np.stack([d[t-k][:,1:3] for k in range(L)],1).reshape(len(t),-1)
    Y=np.stack([x[t+k] for k in range(1,H+1)],1)
    ix=np.clip(x[t].astype(int)[:,None]+K,0,150); pr=(g-50)*b[t]
    loc=np.take_along_axis(pr,ix,1)-np.take_along_axis(pr,x[t].astype(int)[:,None],1)   # profit of nearby prices relative to the current one
    return dict(hist=hist,a=d[t,3:4],Y=Y,bel=b[t],x=x[t][:,None],xh=d[t][:,1:3],loc=loc.astype(np.float32))
B=[build(d,b) for d,b in zip(D,Bf)]
def get(k):
    tr=np.concatenate([b[k] for b in B[:3]]); m,s=tr.mean(0),tr.std(0)+1e-6
    return [torch.tensor(((v-m)/s).astype(np.float32)) for v in (tr,B[3][k],B[4][k])]
def mlp(n,o,w=64): return nn.Sequential(nn.Linear(n,w),nn.ReLU(),nn.Linear(w,w),nn.ReLU(),nn.Linear(w,o))
def train(par,f,Y,ep=20):
    o=torch.optim.Adam(par,1e-3); best=(9e9,None)
    for e in range(ep):
        p=torch.randperm(len(Y[0]))
        for i in range(0,len(p),512):
            j=p[i:i+512]; o.zero_grad(); ((f(0,j)-Y[0][j])**2).mean().backward(); o.step()
        with torch.no_grad():
            v=((f(1,slice(None))-Y[1])**2).mean().item()
            if v<best[0]: best=(v,f(2,slice(None)).clone(),[q.detach().clone() for q in par])
    for q,r in zip(par,best[2]): q.data.copy_(r)
    return best[1]
A,Y=get("a"),get("Y")
def wm(X,d,seed):
    torch.manual_seed(seed); e=mlp(X[0].shape[1],d); u=nn.Sequential(nn.Linear(1,4),nn.ReLU()); p=mlp(d+4,H)
    out=train([*e.parameters(),*u.parameters(),*p.parameters()],lambda i,j:p(torch.cat([e(X[i][j]),u(A[i][j])],1)),Y)
    return e,((out-Y[2])**2).mean().item()
if mode=="ceil":
    for k in ("xh","hist","bel"):
        X=get(k)
        for d in (1,2,3,4,8):
            r=[wm(X,d,s)[1] for s in range(2)]; print(f"next10 from {k:4s} d={d} test={np.mean(r):.4f} sd={np.std(r):.4f}",flush=True)
else:
    X,x,xh=get("hist"),get("x"),get("xh"); loc=get("loc")
    V=torch.linalg.svd(loc[0]-loc[0].mean(0),full_matrices=False); print("local-profit PCs var share",(V[1][:4]**2/(V[1]**2).sum()).numpy().round(3))
    P=[(l@V[2][:3].T) for l in loc]; m,s=P[0].mean(0),P[0].std(0); P=[(q-m)/s for q in P]
    def r2(F,seed=0):
        torch.manual_seed(seed); n=mlp(F[0].shape[1],3); out=train([*n.parameters()],lambda i,j:n(F[i][j]),P,12)
        return (1-((out-P[2])**2).mean(0)/P[2].var(0)).numpy().round(3)
    print("R2 of belief PCs 1-3 on the held-out run"); print("price only     ",r2(x)); print("price+hazard   ",r2(xh))
    for d in (1,2):
        for seed in range(3):
            e,mse=wm(X,d,seed)
            with torch.no_grad(): z=[e(v) for v in X]; sc=[z[0].mean(0),z[0].std(0)+1e-6]; z=[(v-sc[0])/sc[1] for v in z]
            print(f"latent d={d} seed{seed} mse={mse:.3f}  z only {r2(z)}   z+price {r2([torch.cat([a,b],1) for a,b in zip(z,x)])}",flush=True)
