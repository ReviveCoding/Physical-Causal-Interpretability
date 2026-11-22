from stats6 import *
from score import S
def more():
 rank=json.loads((ROOT/'fit/selection.json').read_text())['rank'];out=[];sl=[];mix=[]
 for r in [1,rank]:
  for label,gs,cmd in [('hard_high',['A','B'],32),('hard_low',['A','B'],8),('ordinary',['ordinary'],'real')]:
   names=['last','same','peak','taper','ridge','boost','physics256','inverse1096','paired_reference','ad_target','ad_generic','ad_direct'];mats=[]
   for g in gs:
    y=co(g,cmd,'y');p=arr(g,cmd,'native',r);mat=[]
    for k in names:
     a=co(g,cmd,k)[None] if k in names[:8] else arr(g,cmd,k,r)
     mat.extend([(abs(a-y)-abs(p-y)).mean((0,2)),(abs(np.diff(a)-np.diff(y))-abs(np.diff(p)-np.diff(y))).mean((0,2))])
    mats.append(np.stack(mat,1))
   rng=np.random.default_rng(64197);bs=np.zeros((20000,len(names)*2))
   for v in mats:
    n=len(v)
    for i in range(0,20000,200):
     ix=rng.integers(n,size=(200,n));w=np.bincount((ix+np.arange(200)[:,None]*n).ravel(),minlength=200*n).reshape(200,n)
     bs[i:i+200]+=w@v/(n*len(mats))
   for j,k in enumerate(names):
    for h,metric in enumerate(['factual','effect']):
     idx=2*j+h;lo,hi=np.quantile(bs[:,idx],[.025,.975]);out.append(dict(panel=label,rank=r,comparator=k,estimand=metric,baseline_minus_native=np.mean([v[:,idx].mean() for v in mats]),ci_low=lo,ci_high=hi))
  g='ordinary';d=load('final_ordinary');u=d['u'];p=arr(g,'real','ad_target',r);raw=arr(g,'real','native',r);y=co(g,'real','y')
  for key,mask in [('prior32',(d['h']==32).any(1)),('no_prior32',~(d['h']==32).any(1)),('low_last',d['obs'][:,:,-1].mean(1)<.5),('supply_limited_both',(abs(y-u[:,None])<.05).all(1)),('vehicle_limited_both',((u[:,None]-y)>1).all(1))]:
   sl.append(dict(rank=r,group=key,n=int(mask.sum()),native_MAE=abs(raw[:,mask]-y[mask]).mean() if mask.any() else None,target_MAE=abs(p[:,mask]-y[mask]).mean() if mask.any() else None))
  for g in ['mixS','mixT']:
   truth=co(g,32,'y');true=truth[:,[1,2]]-truth[:,[0]];v=arr(g,32,'mixed_effect',r)
   for j,name in enumerate(['native','corrected']):
    for flip in [False,True]:
     p=v[:,:,:,j];p=p[:,:,::-1] if flip else p
     mix.append(dict(group=g,rank=r,model=name,axis_swapped=flip,P_MAE=abs(p[:,:,0]-true[:,0]).mean(),nuisance_MAE=abs(p[:,:,1]-true[:,1]).mean(),both=((np.sign(p)==np.sign(true)).all(2)).mean()))
 pd.DataFrame(out).to_csv(OUT/'behavior_paired_intervals.csv',index=False);pd.DataFrame(sl).to_csv(OUT/'ordinary_slices.csv',index=False);pd.DataFrame(mix).to_csv(OUT/'mixed_cause_errors.csv',index=False)
if __name__=='__main__':more()

