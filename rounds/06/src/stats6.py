from net6 import *
from pathlib import Path
from scipy.stats import beta
import pandas as pd
from functools import lru_cache
OUT=ROOT/'results';rows=OUT/'rows';seeds=[17,43,97]
@lru_cache(45)
def file(k):
 with np.load(rows/(k+'.npz')) as f:return dict(f)
def key(g,u,v):return f'{g}_{v}_{u}'
def arr(g,u,k,r,v='base'):
 return np.stack([file(key(g,u,v)+f'_{s}_{r}')[k] for s in seeds])
def co(g,u,k,v='base'):return file(key(g,u,v)+'_common')[k]
def loss(g,u,k,r,v='base'):
 y=co(g,u,'y',v)
 if k in ['last','same','peak','taper','ridge','boost','physics256','inverse1096']:p=co(g,u,k,v)[None]
 else:p=arr(g,u,k,r,v)
 return abs(p-y).mean(-1)
def metric_order(g,arm,r):
 q=load('final_'+g)['q'][:,:,2];p=arr(g,32,'probe_'+arm,r)
 return (1+np.sign(np.diff(q,axis=1)[:,0]*np.diff(p,axis=2)[:,:,0]))/2
def stats():
 rank=json.loads((ROOT/'fit/selection.json').read_text())['rank'];support=joblib.load(ROOT/'fit/support.pkl');gates=[];bins=[];tables=[];secondary=[]
 def reg(R,F,name,data,margin=0,side='lower',seedcheck=False):
  assert all(x.ndim==2 and x.shape[1]>0 for x in data)
  gates.append(dict(rank=R,family=F,metric=name,threshold=margin,side=side,seed_check=seedcheck,parts=data))
 def exact(R,name,flags,target,lower):
  n=len(flags);k=int(flags.sum());alpha=.0125
  lo=0 if k==0 else beta.ppf(alpha,k,n-k+1);hi=1 if k==n else beta.ppf(1-alpha,k+1,n-k)
  bins.append(dict(rank=R,family='M',metric=name,n=n,k=k,mean=k/n,lcb=lo,ucb=hi,threshold=target,side='lower' if lower else 'upper',passed=bool(lo>target if lower else hi<target)))
 hard=['A','B']
 for r in [1,rank]:
  def M(n,fn,t=0,sd=False):reg(r,'M',n,[fn(g) for g in hard],t,'lower',sd)
  def G(n,fn,t=0,sd=False):reg(r,'G',n,[fn(g) for g in hard],t,'lower',sd)
  delta=lambda x:x[...,1]-x[...,0]
  M('native_signed_H_minus_L',lambda g:np.sign(delta(co(g,32,'y')))*(delta(arr(g,32,'native',r))-delta(arr(g,8,'native',r))),.1,True)
  for rule in ['last','peak','same']:
   M('high_effect_MAE_vs_'+rule,lambda g:abs(delta(co(g,32,rule))-delta(co(g,32,'y')))-abs(delta(arr(g,32,'native',r))-delta(co(g,32,'y'))))
  M('P_order',lambda g:metric_order(g,'P',r),.6)
  for k in ['b','pooled','init']:M('order_advantage_vs_'+k,lambda g:metric_order(g,'P',r)-metric_order(g,k,r),.03)
  reg(r,'M','equal_acceptance_P_order',[metric_order('eqA','P',r)],.55)
  reg(r,'M','same_P_predicted_drift',[abs(delta(arr('eqP',32,'probe_P',r)))],1,'upper')
  M('high_loss_increase',lambda g:loss(g,32,'erase',r)-loss(g,32,'native',r),.1,True)
  for k in ['pooled','wrong']:
   def diff(g,u):return loss(g,u,'equalT_'+k,r)-loss(g,u,'equalV_'+k,r)
   M('high_minus_low_vs_'+k,lambda g:diff(g,32)-diff(g,8),.1,True);d=diff('fixed',24);reg(r,'M','fixed24_vs_'+k,[d[:,::2]-d[:,1::2]],0,'lower',True)
  M('independent_recovery',lambda g:loss(g,32,'erase',r)-loss(g,32,'rescue_oriented',r),.1,True)
  for k in ['reversed','generic','sameP']:M('oriented_vs_'+k,lambda g:loss(g,32,'rescue_'+k,r)-loss(g,32,'rescue_oriented',r))
  for g,us in [('noise',[8,32]),('fixed',[24])]:
   flags=np.logical_or.reduce([(abs(arr(g,u,'native',r)-arr(g,u,'erase',r))>=1).any((0,2)) for u in us])
   exact(r,g+'_null_risk',flags if g=='noise' else flags[1::2],.05,False)
  for g in hard:
   mask=arr(g,32,'donor_ok',r)[0].copy();exact(r,g+'_donor_coverage',mask,.90,True)
   for u in [8,32]:
    for wet in ['restore','erase']:mask&=(arr(g,u,'dist_'+wet,r)<=support[17][r]['lim']).all(0)
   exact(r,g+'_support_fraction',mask,.90,True)
   if mask.any():secondary.append(dict(rank=r,metric=g+'_supported_recovery',n=int(mask.sum()),value=(loss(g,32,'erase',r)-loss(g,32,'rescue_oriented',r))[:,mask].mean()))
  G('hard_gain_vs_intact',lambda g:loss(g,32,'native',r)-loss(g,32,'ad_target',r),.1,True)
  for ar in arms:
   if ar!='target':G('hard_gain_vs_'+ar,lambda g:loss(g,32,'ad_'+ar,r)-loss(g,32,'ad_target',r),.02,True)
  reg(r,'G','ordinary_MAE_increase',[loss('ordinary','real','ad_target',r)-loss('ordinary','real','native',r)],.1,'upper')
  for k in ['last','peak','same','taper','ridge','boost','physics256','inverse1096']:reg(r,'practical','hard_gain_vs_'+k,[loss(g,32,k,r)-loss(g,32,'ad_target',r) for g in hard])
  for g in ['A','B','ordinary','fixed','noise','eqA','eqP','blind','id']:
   vs=['base','alt','noisy','missing'] if g in ['A','B','ordinary'] else ['base']
   for v in vs:
    for u in ([24] if g=='fixed' else [8,32,'real'] if g=='ordinary' else [8,32]):
     ks=['native','paired_reference','ad_target','ad_generic','ad_direct','taper','same','last','peak','ridge','boost','physics256','inverse1096']
     for k in ks:
      l=loss(g,u,k,r,v);p=(co(g,u,k,v)[None] if k in ks[5:] else arr(g,u,k,r,v));y=co(g,u,'y',v);de=delta(y);dp=delta(p);mask=abs(de)>=1
      tables.append(dict(panel=g,variant=v,query=u,rank=r,model=k,roots=len(y),factual_MAE=l.mean(),effect_MAE=np.mean(abs(dp-de)),bias=(p-y).mean(),effect_bias=np.mean(dp-de),mean_abs_effect=np.abs(dp).mean(),eligible_sign=int(mask.sum()),sign_accuracy=np.mean(np.sign(dp[:,mask])==np.sign(de[mask])) if mask.any() else None))
  for c in ['mixed_ridge','inverse']:
   wins=[];rates=[]
   for g in ['mixS','mixT']:
    y=co(g,32,'y');truth=y[:,[1,2]]-y[:,[0]];v=arr(g,32,'mixed_effect',r);p=v[:,:,:,1];op=arr(g,32,'mixed_ridge',r) if c=='mixed_ridge' else co(g,32,'inverse_effect')[None]
    both=(np.sign(p)==np.sign(truth)).all(-1);old=(np.sign(op)==np.sign(truth)).all(-1)
    f=arr(g,32,'ad_target',r)[:,:,3];base=arr(g,32,'ad_generic',r)[:,:,3] if c=='mixed_ridge' else co(g,32,'inverse1096')[None,:,3]
    gain=abs(base-y[:,3])-abs(f-y[:,3]);win=(both&~old&(gain>=.1));lose=(~both&old&(gain<=-.1));net=win.astype(float)-lose;wins.append(net)
    cnt=np.sum(truth[:,0]>0);rates.append(min(cnt,len(truth)-cnt))
    secondary.append(dict(rank=r,metric=g+'_'+c,n=len(y),pos_P=int(cnt),neg_P=int(len(y)-cnt),new_both=both.mean(),native_both=(np.sign(v[:,:,:,0])==np.sign(truth)).all(-1).mean(),old_both=old.mean(),effect_MAE=np.abs(p-truth).mean(),win=win.mean(),lose=lose.mean(),interaction=np.abs(y[:,3]-y[:,1]-y[:,2]+y[:,0]).mean(),joint_table=[[np.mean((both.astype(int)-old.astype(int)==i)&(np.where(gain>=.1,1,np.where(gain<=-.1,-1,0))==j)) for j in [-1,0,1]] for i in [-1,0,1]]))
   reg(r,'secondary','same_case_vs_'+c,wins)
  for wet in ['grad','rand','shuffle','pooled','wrong']:
   for g in hard:
    secondary.append(dict(rank=r,metric=g+'_'+wet,n=1024,order=metric_order(g,wet,r).mean(),native_damage=(loss(g,32,'full_'+wet,r)-loss(g,32,'native',r)).mean(),rescue=(loss(g,32,'full_'+wet,r)-loss(g,32,'rescue_control_'+wet,r)).mean() if wet in ['grad','rand'] else None))
  for g in hard:
   for action in ['dose_0.25','dose_0.5','dose_0.75','erase','cond','fullsegment','ad_read_replaced']:
    v=loss(g,32,action,r)-loss(g,32,'native',r);secondary.append(dict(rank=r,metric=g+'_'+action,n=1024,value=v.mean()))
  dif=np.abs(delta(arr('id',32,'native',r)));assert dif.max()<1e-4; blind=abs(delta(co('blind',32,'y')))/2
  secondary.append(dict(rank=r,metric='unidentifiable_MAE_floor',n=len(blind),value=blind.mean(),max_native_output_difference=np.abs(delta(arr('blind',32,'native',r))).max()))
 # Share bootstrap weights for identically sized strata/paired arms and seeds.
 groups=collections.defaultdict(list)
 for a in gates:groups[tuple(x.shape[1] for x in a['parts'])].append(a)
 for ns,group in groups.items():
  rng=np.random.default_rng(64197);est=sum(np.array([a['parts'][j].mean(axis=0).mean() for a in group]) for j in range(len(ns)))/len(ns);bs=np.zeros((20000,len(group)))
  for j,n in enumerate(ns):
   data=np.stack([a['parts'][j].mean(0) for a in group],1)
   for i in range(0,20000,200):
    inds=rng.integers(n,size=(200,n));ws=np.bincount((inds+np.arange(200)[:,None]*n).ravel(),minlength=200*n).reshape(200,n);bs[i:i+200]+=ws@data/(n*len(ns))
  for ix,a in enumerate(group):
   parts=a.pop('parts');lo,ci1,ci2,hi=np.quantile(bs[:,ix],[.0125,.025,.975,.9875]);ps=np.mean([x.mean(1) for x in parts],0);ok=np.all(ps>0) if a['seed_check'] else True
   a.update(mean=est[ix],lcb=lo,ucb=hi,ci95=[ci1,ci2],seeds=ps,passed=bool(ok and (lo>a['threshold'] if a['side']=='lower' else hi<a['threshold'])))
 gates+=bins;write(OUT/'decisions.json',gates);write(OUT/'secondary.json',secondary);pd.DataFrame(tables).to_csv(OUT/'comparisons.csv',index=False)
 for r in [1,rank]:
  for f in ['M','G']:
   gs=[a for a in gates if a['family']==f and a['rank']==r];print(r,f,sum(v['passed'] for v in gs),len(gs))
if __name__=='__main__':stats()

