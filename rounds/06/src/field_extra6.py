from field6 import *
r2=BASE/'r5_external/r2/Physical_Causal_Followup_v2';r3=BASE/'r5_external/r3/Physical_Causal_Third_Experiments'
sys.path.insert(0,str(r2/'src'))
from field_models import features as legacy_inputs
def frozen_uk(X,M,e):
 base,cap,raw,taper,_=legacy_inputs(X,M);age,last,prior=e[:,:3].T
 rich=np.column_stack([base,age,last,prior,last-prior,last-raw,taper-raw,M.sum(1),np.ptp(X[:,:9],axis=1)])
 fit=joblib.load(r3/'results/uk_models.joblib')[1][1];return np.maximum(0,taper+fit.predict(rich))
def selected_rank():
 rank=json.loads((ROOT/'fit/selection.json').read_text())['rank']
 if type(rank) is not int or rank not in (2,4):
  raise ValueError("Expected a selected adapter rank of 2 or 4")
 return rank

def target_errors(predictions, y, rank):
 return np.stack([abs(predictions[f'target{rank}_{s}']-y) for s in (17,43,97)]).mean(0)

def baselines():
 ranks=(1,selected_rank())
 records=[];bounds=[]
 for site in ['caltech','jpl']:
  z=np.load(fielddir/f'acn_{site}.npz');X=z['X'];mask=z['mask'];sid=z['meta_sid'][z['sid']];dv=z['meta_dev'][z['sid']];y=z['Y']
  assert not set(sid)&set(np.load(R5/'data'/f'acn_{site}.npz')['meta_sid'])
  for track in ['observed_at_cut','hold_last_history_pilot']:
   xx=X.copy()
   if track.startswith('hold'):xx[:,8]=xx[:,7]
   x,cap,raw,taper,_=legacy_inputs(xx,mask);pr={};prev=dict(np.load(fielddir/f'ACN_{site}_{track}.npz'))
   for src in sorted((r3/'results').glob(f'us_model_{site}_*.joblib')):
    (ridge0,direct,res,g),_,_=joblib.load(src);corr=np.maximum(0,cap+res.predict(x));gate=g.predict(np.c_[x,corr-cap])>0
    for key,val in [('ridge',np.maximum(0,ridge0.predict(x))),('direct',np.maximum(0,direct.predict(x))),('resid',corr),('gate',np.where(gate,corr,cap))]:pr[src.stem+'_'+key]=val
   errors={f't{r}':target_errors(prev,y,r) for r in ranks}
   for key,val in pr.items():
    z0=pd.DataFrame(dict(s=sid,device=dv,w=z['time']//604800,mae=abs(val-y),bias=val-y,**errors)).groupby('s').agg({'device':'first','w':'first','mae':'mean','bias':'mean',**{k:'mean' for k in errors}})
    records.append(dict(site=site,track=track,method=key,mae=z0.mae.mean(),bias=z0.bias.mean()))
    for r in ranks:
     delta=z0.mae-z0['t'+str(r)]
     for cluster in ['device','w']:
      a=pd.DataFrame(dict(d=delta,g=z0[cluster])).groupby('g').d.agg(['sum','size']);rng=np.random.default_rng(64197);ix=rng.integers(len(a),size=(10000,len(a)));b=a['sum'].to_numpy()[ix].sum(1)/a['size'].to_numpy()[ix].sum(1)
      bounds.append(dict(site=site,track=track,rank=r,method=key,cluster=cluster,gain=delta.mean(),lo=np.quantile(b,.025),hi=np.quantile(b,.975)))
   np.savez_compressed(fielddir/f'ACN_{site}_{track}_frozen_refs.npz',**pr)
 pd.DataFrame(records).to_csv(fielddir/'archived_predictors.csv',index=False);pd.DataFrame(bounds).to_csv(fielddir/'archived_predictors_intervals.csv',index=False)
if __name__=='__main__':baselines()

