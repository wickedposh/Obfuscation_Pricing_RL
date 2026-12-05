"""Simulate one run (arg: seed) and save the trajectory d{s}.npy and the producer belief b{s}.npy."""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); DATA = os.path.join(HERE, "data")
sys.path.insert(0, os.path.dirname(HERE))
import sys, numpy as np
import transient_vs_equilibrium as T
log=[]; O=T.ProducerBelief
class P(O):
    def update(s,p,a): log.append(s.Ahat.astype(np.float32).copy()); super().update(p,a)   # belief BEFORE the update, same time as h_t
T.ProducerBelief=P
s=int(sys.argv[1]); d=T.collect_full(T=25000,seed=s)
os.makedirs(DATA, exist_ok=True); np.save(f"{DATA}/d{s}.npy", d); np.save(f"{DATA}/b{s}.npy", np.array(log))
