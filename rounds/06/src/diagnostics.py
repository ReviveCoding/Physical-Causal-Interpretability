from net6 import *
from time import perf_counter
import pandas as pd,resource
from score import S

def supplementary():
 di=load('discovery');se=load('selection');hard=join([load('final_A'),load('final_B')]);cal=load('calibration');rd=[];metrics=[];timings=[];cv=[];limits=[];trajectory=[];selex=json.loads((ROOT/'fit/selection.json').read_text())
 for seed in S:
  e=joblib.load(ROOT/'fit'/f'axis_{seed}.pkl')['erm'];m=model(seed);bh,zh,b,y=matrices(hard,m,32);bd,zd,bf,yd=matrices(di,m,32)
  for r in [1,selex['rank']]:
   ent=e[r];site=ent['site'];U=ent['bases']['P'];sigmat=[]
   for g in ['A','B','ordinary','eqA','eqP','noise']:
    d=load('final_'+g);base,z,fx,y=matrices(d,m,32);z=z[:,:,site];a_hat=pp(ent['a_probe'],feat(fx,z,U));p_hat=pp(ent['probes']['P'],feat(fx,z,U))
    metrics.append(dict(seed=seed,rank=r,group=g,nominal_P_MAE=abs(p_hat-d['q'][:,:,2]).mean(),effective_A_MAE=abs(a_hat-d['av']).mean(),corr_effective_A=np.corrcoef(a_hat.ravel(),d['av'].ravel())[0,1]))
   for level in [16,20,24,28,32]:
    tr=(di['q'][:,:,2]!=level).all(1);pc=ridge(feat(bf[tr],zd[tr,:,site],U),di['q'][tr,:,2]);z=pp(pc,feat(b,zh[:,:,site],U));mask=hard['q'][:,:,2]==level
    cv.append(dict(seed=seed,rank=r,level=level,n=int(mask.sum()),mae=abs(z[mask]-level).mean() if mask.any() else None))
   for g in ['A','B']:
    d=load('final_'+g);xx,yy,_=dataset(d,32);base,z,fx,y=matrices(d,m,32);z=z[:,:,site];native=out(m,tt(base)).numpy();diff=z-z[:,::-1]
    for name in ['P','pooled','wrong','grad','rand']:
     V=ent['bases'][name];vv=(diff@V)@V.T
     for frac in [0,.25,.50,.75,1]:
      pred=edit(m,base,site,-frac*vv);rd.append(dict(seed=seed,rank=r,group=g,basis=name,frac=frac,mae=abs(pred-y).mean(),gain=(abs(native-y)-abs(pred-y)).mean(),mean_norm=norm(frac*vv).mean()))
    # Conditional read-coordinate permutation uses held-out calibration roots of the same group and query.
    bank=sub(cal,cal['g']==g);_,zc,_,_=matrices(bank,m,32);ix=[int(token(rid,'conditional-permute')[:16],16)%len(bank['c']) for rid in d['ids']];zperm=zc[ix,:,site]
    alt=adapter_pred(m,base,site,zperm,fx,ent['adapters']['target']).numpy();reg=adapter_pred(m,base,site,z,fx,ent['adapters']['target']).numpy()
    sigmat.append((abs(alt-y)-abs(reg-y)).mean())
   limits.append(dict(rank=r,seed=seed,conditional_read_permutation_loss_A=np.mean(sigmat)))
   x0=dataset(cal,32)[0][0,0][None];t0=tt(x0);bb=features(x0);base,z=get(m,x0);times={k:[] for k in ['intact','target_uncached','target_cached']}
   for i in range(165):
    for name in times:
     a=perf_counter()
     if name=='intact':v=m.out(m.encode(t0))*32
     else:
      ba,zz=get(m,x0) if name.endswith('uncached') else (base,z);v=adapter_pred(m,ba,site,zz[:,site],bb,ent['adapters']['target'])
     if i>=15:times[name].append((perf_counter()-a)*1e3)
   for name,v in times.items():timings.append(dict(seed=seed,rank=r,name=name,n=len(v),p50_ms=np.median(v),p95_ms=np.quantile(v,.95),process_peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
  # Repeat the native direction and location search at each historic training stage under the same budget.
  for lab in ['true','permuted']:
   for step0 in [0,25,50,100,200]:
    m0=model(seed,'init');m0.load_state_dict(torch.load(ROOT/'fit'/f'trajectory_{seed}_{lab}_{step0}.pt',weights_only=True));_,zd,b0,_=matrices(di,m0,32);_,zv,b1,_=matrices(se,m0,32)
    for r in [1,2,4]:
     vals=[]
     for h in range(9):
      dz=zd[:,1,h]-zd[:,0,h];cov=lambda mask:dz[mask].T.astype('d')@dz[mask]/mask.sum()
      U=direction(cov(np.isin(di['g'],['A','B'])),np.mean([cov(di['g']==g) for g in ['S','T','noise']],0),r)
      p=ridge(feat(b0,zd[:,:,h],U),di['q'][:,:,2]);vals.append(criterion(pp(p,feat(b1,zv[:,:,h],U)),se))
     h=max(range(9),key=lambda j:vals[j]);trajectory.append(dict(seed=seed,training=lab,step=step0,rank=r,site=h,order=vals[h][0],mae=-vals[h][1]))
 for name,v in [('mechanism_dose',rd),('semantic_readouts',metrics),('held_P_transfer',cv),('latency',timings),('read_permutation',limits),('trajectory_refit',trajectory)]:pd.DataFrame(v).to_csv(ROOT/'results'/(name+'.csv'),index=False)
if __name__=='__main__':supplementary()

