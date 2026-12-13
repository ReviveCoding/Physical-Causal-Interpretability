from field_extra6 import *
from uk6 import wx,dir0,sha1

def main():
 rank=selected_rank()
 z=np.load(fielddir/'uk_independent.npz');sid=z['sid'];times=z['time'];ix_by={(s,int(t)):i for i,(s,t) in enumerate(zip(sid,times))};members=set(sid);trend=np.full((len(sid),11),np.nan);alltr=None
 for j in range(16):
  ds=pd.concat([pd.read_pickle(p) for p in sorted(dir0.glob(f'{j:02}_*.pkl'))],ignore_index=True)
  for (dv,tx),g in ds.groupby(['charger','transaction'],sort=False):
   s=sha1('uk|'+dv+'|'+tx)
   if s not in members:continue
   g=g.sort_values('time',kind='stable').drop_duplicates('time',keep='last')
   for t,x,y,ma,e,vec in wx(g.time.to_numpy(),g.current.to_numpy(),g.pilot.to_numpy(),'arrival'):
    if alltr is None:alltr=np.full((len(sid),len(vec)),np.nan)
    alltr[ix_by[s,int(t)]]=vec
 assert np.isfinite(alltr).all()
 modelz=joblib.load(field5.R4/'results/uk_fit_arrival.joblib');results=[]
 for track in ['observed_at_cut','hold_last_history_pilot']:
  xx=z['X'].copy();ma=z['mask'];y=z['Y'];e=z['extra'];p=dict(np.load(fielddir/f'UK_independent_{track}.npz'))
  if track.startswith('hold'):xx[:,8]=xx[:,7]
  base,cap,raw,taper,_=legacy_inputs(xx,ma);age,last,prior=e.T;rich=np.c_[base,age,last,prior,last-prior,last-raw,taper-raw,ma.sum(1),np.ptp(xx[:,:9],axis=1)];extended=np.c_[rich,alltr]
  pred={}
  for k,x in [('binned',base),('instant_only',np.c_[base,last,last-raw]),('rich_refit',rich),('trend',extended),('asymmetric',extended)]:
   pred[k]=np.maximum(0,taper+modelz['models'][k].predict(x))
  a=modelz['alpha'];pred['selected']=(1-a)*pred['rich_refit']+a*pred['trend'];pred['r3frozen']=frozen_uk(xx,ma,e)
  selected_error=target_errors(p,y,rank)
  for k,v in pred.items():
   err=v-y;d=pd.DataFrame(dict(s=sid,dev=z['device'],week=times//604800,abs=abs(err),bias=err,selected=selected_error)).groupby('s').agg(dict(dev='first',week='first',abs='mean',bias='mean',selected='mean'))
   for typ in ['dev','week']:
    g=(d['abs']-d.selected).groupby(d[typ]).agg(['sum','size']);rng=np.random.default_rng(64197);v0=[]
    for rep in range(50):
     draw=rng.integers(len(g),size=(200,len(g)));v0.extend(g['sum'].to_numpy()[draw].sum(1)/g['size'].to_numpy()[draw].sum(1))
    results.append(dict(site='UK_independent',rank=rank,track=track,reference=k,mae=d['abs'].mean(),bias=d.bias.mean(),cluster=typ,gain=(d['abs']-d.selected).mean(),lo=np.quantile(v0,.025),hi=np.quantile(v0,.975)))
  np.savez_compressed(fielddir/f'UK_independent_{track}_legacy_refs.npz',**pred)
 pd.DataFrame(results).to_csv(fielddir/'uk_archived_reference.csv',index=False)
 write(fielddir/'cutoff_semantics.json',{'ACN':'Extractor chooses a valid measured pilot timestamp as cutoff and X[:,8] is the observed pilot at that time. Assuming the last known measurement persists gives exactly the observed_at_cut forecast, independent command issue time unavailable. hold_last_history_pilot carries the mean pilot of the last completed bin, a separate sensitivity.','UK':'Arrival extractor uses the last valid pilot timestamp <= cutoff; same distinction as ACN.','KIT':'Historical timed supply response. No new vehicles or independently measured nominal P.','operations':'Physical intervention limited to simulator. Zero field sites with independently time-linked future command issuance for the registered primary field claim.'})
if __name__=='__main__':main()

