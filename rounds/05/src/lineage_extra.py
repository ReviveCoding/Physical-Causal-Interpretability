"""Single-world coincidence sensitivity beyond the registered four-world exclusion."""
import sys,json
from pathlib import Path
import numpy as np,pandas as pd
from data5 import *
from history5 import roles
from legacy_data import setup,simulate
from stats5 import PANELS,load
def worldkey(q,cap,cmd):
    return sha(np.r_[cap,cmd,q].astype('<f8').tobytes())
def main():
    old=set();obs4=set()
    for role,p,n,ini,kind in roles():
        d=setup(role,p,n,kind,initializer=ini)
        for z,c,u in zip(d['q'],d['cap'],d['cmd']):
            old.update(worldkey(s,c,u) for s in z)
        if role.startswith('pci4/'):
            clean=twoterm(d['q'],d['cap'],d['cmd']);meter=np.maximum(0,clean[:,:,:8]+d['noise'][:,None,:])
            for i,m in enumerate(meter):
                raw=np.where(d['mask'][i][None,:],m,-999.).astype('<f4');obs4.add(sha(d['cmd'][i].astype('<f8').tobytes()+raw.tobytes()))
    for role in ['init','train','dev','cal']:
        d=readset(role)
        for z,c,u in zip(d['q'],d['cap'],d['cmd']):old.update(worldkey(s,c,u) for s in z)
    flags=[];counts={};meas_raw=0
    for role in PANELS:
        d=readset(role);flag=np.array([any(worldkey(s,c,u) in old for s in z) for z,c,u in zip(d['q'],d['cap'],d['cmd'])]);flags.extend(flag);counts[role]=int(flag.sum())
        for alt in [False,True]:
            clean=twoterm(d['q'],d['cap'],d['cmd']) if alt else simulate(d['q'],d['cap'][:,None],d['cmd'][:,None,:])[0]
            meter=np.maximum(0,clean[:,:,:8]+d['noise'][:,None,:])
            for i,m in enumerate(meter):
                raw=np.where(d['mask'][i][None,:],m,-999.).astype('<f4');meas_raw+=sha(d['cmd'][i].astype('<f8').tobytes()+raw.tobytes()) in obs4
    assert meas_raw==0
    flags=np.asarray(flags);t=load(PANELS,'nom','target');pi=t['panel'];sub=t['sub'];out={}
    for model in ['LegacyAllEdges','LegacyTaper','ParallelSwap','SharedEdges','SharedSwap','physics256','inverse1096']:
        vals=[]
        for s in ([17,43,97] if model not in ['physics256','inverse1096'] else [None]):
            v=load(PANELS,'nom',f'{model}_{s}_fixed' if s else model);err=abs(v['f']-t['y'][:,0])
            by=[]
            for p in (2,3,4):
                use=(pi==p)&~flags;by.append(np.mean([err[use&(sub==j)].mean() for j in (0,1,2)]) if p>=3 else err[use].mean())
            vals.append(np.mean(by))
        out[model]=float(np.mean(vals))
    savej(RES/'single_world_sensitivity.json',dict(single_world_dictionary=len(old),any_world_overlap_by_panel=counts,nominal_OOD_MAE_excluding_any_single_world_coincidence=out,historical_R4_alternate_observed_quartets_scanned=len(obs4),observed_quartet_collisions=meas_raw))
if __name__=='__main__':main()
