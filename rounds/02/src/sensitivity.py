import json
import numpy as np,pandas as pd
from followup_io import RES,save
from data import setup
from summarize import boots,ARMS,SEEDS
from mechanism_data import PANELS
def signatures(d,factual=False):
    sig=[]
    for i in range(len(d['ids'])):
        tail=(float(d['cap'][i]),*d['cmd'][i].tolist())
        sig.append({tuple(row)+tail for row in (d['q'][i,:1] if factual else d['q'][i])})
    return sig
def main():
    seen=set()
    for role,n,init in [('initial',3072,True),('discover',2048,False),('loss',4096,False),('pool',4096,False)]:
        d=setup('main/'+role,'T1',n,initializer=init)
        for s in signatures(d):seen.update(s)
    for i in range(6):
        d=setup('pci_v2/acq/pool/'+str(i),'T1',4096)
        for s in signatures(d):seen.update(s)
    target=np.load(RES/'acq_test.npz');still=[];removed={}
    for k,p in enumerate(['T1','T2','T3','T4']):
        d=setup('pci_v2/acq/final',p,1024);assert np.array_equal(d['ids'],target['ids'][k])
        match=np.array([bool(s&seen) for s in signatures(d,True)]);still.append(~match);removed[p]=int(match.sum())
    rows=[]
    for pool in range(6):
        for seed in SEEDS:
            d=np.load(RES/f'acq_pool_{pool}_{seed}.npz')
            for method in ARMS:
                err=abs(d[method]-target['truth']);pan=[]
                for k in range(4):
                    groups=range(3) if k>=2 else [None]
                    pan.append(np.mean([err[k,still[k]&((target['sub'][k]==g) if g is not None else True)].mean() for g in groups]))
                rows.append(dict(pool=pool,seed=seed,method=method,ood=np.mean(pan[1:])))
    pd.DataFrame(rows).to_csv(RES/'acq_collision_sensitivity.csv',index=False);save('acq_collision_counts.json',removed)
    hybrid=[]
    for panel in PANELS:
        z=np.load(RES/f'hybrid_{panel}.npz');ax=z['axis'];truth=z['truth']
        weight=np.zeros_like(truth)
        for a in range(3):
            for b in range(3):
                if a==b:continue
                m=(ax==a)&(ax[:,::-1]==b);weight[m]=len(ax)/(6*m.sum())
        for l,r in [('reconstructed_axis','observed_mixed_axis'),('reconstructed_axis','reconstructed_full'),('reconstructed_axis','reconstructed_wrong_axis')]:
            v=((abs(z[l]-truth)-abs(z[r]-truth))*weight).sum(1)
            lo,hi=boots(v);hybrid.append(dict(panel=panel,method=l,ref=r,delta=v.mean(),lo=lo,hi=hi))
    pd.DataFrame(hybrid).to_csv(RES/'hybrid_contrasts.csv',index=False)
if __name__=='__main__':main()
