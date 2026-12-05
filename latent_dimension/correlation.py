"""corr(price, hazard) vs corr(price, 1/hazard), sims 0-2."""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); DATA = os.path.join(HERE, "data")
sys.path.insert(0, os.path.dirname(HERE))
import numpy as np, sys
D=[np.load(f"{DATA}/d{s}.npy").astype(float) for s in range(3)]
def rank(a):
    u,inv,c=np.unique(a,return_inverse=True,return_counts=True); cs=np.cumsum(c); return (cs-(c-1)/2)[inv]
r=lambda a,b:np.corrcoef(a,b)[0,1]
c=50.
def stats(x,h):
    y=1/h
    # correlation ratio of h given x (x sits on an integer grid): variance of h explained by ANY function of x
    _,inv=np.unique(x,return_inverse=True); m=np.bincount(inv,h)/np.bincount(inv)
    eta_h=1-np.var(h-m[inv])/np.var(h)
    my=np.bincount(inv,y)/np.bincount(inv); eta_y=1-np.var(y-my[inv])/np.var(y)
    return r(x,h),r(x,y),r(rank(x),rank(h)),eta_h,eta_y,np.mean(x-c-y),np.std(x-c-y),np.std(x),np.polyfit(y,x,1)[0]
names="corr(x,h) corr(x,1/h) spearman eta2(h|x) eta2(1/h|x) mean(x-c-1/h) sd(resid) sd(x) slope".split()
def table(lab,sel):
    R=np.array([stats(*sel(d)) for d in D]); print(lab)
    for n,m,s in zip(names,R.mean(0),R.std(0)): print(f"   {n:16s} {m:8.4f} +/- {s:.4f}")
def mk(lo,hi):
    def f(d):
        e=d[lo:hi]; e=e[e[:,2]>=.005]; return e[:,1],e[:,2]
    return f
for d in D: print("kept frac",np.mean(d[:,2]>=.005),"x range",d[:,1].min(),d[:,1].max(),"unique x",len(np.unique(d[:,1])),"h pct",np.percentile(d[:,2],[0,1,50,99,100]).round(4))
table("post burn-in (t>=2000)",mk(2000,25000)); table("full run",mk(0,25000))
print("\nwindows: corr(x,h)  corr(x,1/h)")
for lo in range(0,25000,2500):
    R=np.array([stats(*mk(lo,lo+2500)(d)) for d in D]); print(f"{lo:6d}-{lo+2500:<6d} {R[:,0].mean():+.3f}+/-{R[:,0].std():.3f}  {R[:,1].mean():+.3f}+/-{R[:,1].std():.3f}")
