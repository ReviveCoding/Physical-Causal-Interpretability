from net6 import *
import pandas as pd,subprocess
import acn_acquire,field5
from types import ModuleType
from scipy.stats import norm
fielddir=ROOT/'results/field';fielddir.mkdir(exist_ok=True);metrics=[];contr=[];cohorts={}
def acquire():
 # Preserve the legacy extractor and every existing file. Extend its exclusion manifest with R5.
 source=Path(acn_acquire.__file__).read_text()
 hook="    for group in previous_times:"
 extra="""    for p in (EXT.parent/'Physical_Causal_R5_Canonical/data').glob('acn_*.npz'):
        z=np.load(p);site=p.stem.replace('acn_','');previous_ids.update(z['meta_sid'].tolist())
        for dv,st in zip(z['meta_dev'],z['meta_start']):previous_times[site,str(dv)].append(st)
"""
 mod=ModuleType('acn6runtime');sys.modules[mod.__name__]=mod;exec(compile(source.replace(hook,extra+hook),str(acn_acquire.__file__),'exec'),mod.__dict__)
 mod.RES=fielddir;mod.DATA=fielddir;mod.main()
def summary(name,X,mask,y,sid,device,clock,extra=None):
 mask=np.asarray(mask,bool);sid=np.asarray(sid);clock=np.asarray(clock);device=np.asarray(device);extra={} if extra is None else extra
 rank=json.loads((ROOT/'fit/selection.json').read_text())['rank'];cohorts[name]=dict(sessions=len(set(sid)),devices=len(set(device)),windows=len(y),issued_time_independently_linked=False,known_vehicle_P=False)
 for track in ['observed_at_cut','hold_last_history_pilot']:
  v=np.array(X,copy=True)
  if track.startswith('hold'):v[:,8]=v[:,7]
  x,cap,taper=field5.inputs(v,mask);bb=features(x,mask);pred=dict(last=cap,taper=taper,same=np.clip(bb[:,0,5],0,v[:,8]))
  if track=='observed_at_cut':pred.update(extra)
  for s in [17,43,97]:
   m=model(s);b,z=get(m,x);pred['native'+str(s)]=out(m,tt(b)).numpy()[:,0];e=joblib.load(ROOT/'fit'/f'axis_{s}.pkl')['erm']
   for r in [1,rank]:
    a=e[r];pred[f'target{r}_{s}']=adapter_pred(m,b,a['site'],z[:,:,a['site']],bb,a['adapters']['target']).numpy()[:,0]
  if name.startswith('ACN'):
   # Archived learned Transformer uses the same 8-bin inputs, no unavailable vehicle telemetry.
   from model5 import loadnet
   for s in [17,43,97]:
    net=loadnet('LegacyAllEdges',s);pred['legacy'+str(s)]=np.concatenate([(net.head(net.encode(c)).detach().numpy().ravel()*32) for c in tt(x[:,0]).split(512)])
  np.savez_compressed(fielddir/(name+'_'+track+'.npz'),session=sid,device=device,time=clock,Y=y,**pred)
  for sl,ok in [('all',np.ones(len(y),bool)),('low',bb[:,0,1]<=.5),('up',X[:,8]-X[:,7]>=2),('down',X[:,8]-X[:,7]<=-2),('missing',~mask.all(1))]:
   if not ok.any():continue
   dv=pd.DataFrame({'sid':sid[ok],'device':device[ok],'week':clock[ok]//604800});errors={k:np.array(p)[ok]-y[ok] for k,p in pred.items()};z0=dv.assign(**{k:abs(v) for k,v in errors.items()}).groupby('sid').agg({**{k:'mean' for k in errors},'week':'first','device':'first'})
   for k in errors:metrics.append(dict(site=name,track=track,slice=sl,method=k,sessions=len(z0),windows=int(ok.sum()),devices=z0.device.nunique(),mae=z0[k].mean(),bias=pd.Series(errors[k]).groupby(dv.sid).mean().mean()))
   if sl!='all':continue
   for r in [1,rank]:
    for bench in ['native','last','same','taper']+(['legacy'] if name.startswith('ACN') else list(extra) if track=='observed_at_cut' else []):
     ref=z0[[bench+str(s) for s in [17,43,97]]].mean(1) if bench in ['native','legacy'] else z0[bench]
     gain=ref-z0[[f'target{r}_{s}' for s in [17,43,97]]].mean(1)
     for col in ['device','week']:
      v0=pd.DataFrame({'gain':gain,'id':z0[col]}).groupby('id').gain.agg(['size','sum']);rng=np.random.default_rng(64197);bs=[]
      for i in range(100):
       ix=rng.integers(len(v0),size=(100,len(v0)));bs.extend(v0['sum'].to_numpy()[ix].sum(1)/v0['size'].to_numpy()[ix].sum(1))
      contr.append(dict(site=name,track=track,rank=r,ref=bench,cluster=col,groups=len(v0),gain=gain.mean(),lo=np.quantile(bs,.025),hi=np.quantile(bs,.975)))
def main():
 assert (ROOT/'freeze.json').exists();acquire()
 for s in ['caltech','jpl','office_01']:
  path=fielddir/f'acn_{s}.npz'
  if path.exists():
   z=np.load(path);idx=z['sid'];summary('ACN_'+s,z['X'],z['mask'],z['Y'],z['meta_sid'][idx],z['meta_dev'][idx],z['time'])
  else:cohorts['ACN_'+s]={'sessions':0}
 field5.summary=summary;field5.uk();field5.kit()
 pd.DataFrame(metrics).to_csv(fielddir/'metrics.csv',index=False);pd.DataFrame(contr).to_csv(fielddir/'contrasts.csv',index=False);write(fielddir/'cohorts.json',cohorts)
if __name__=='__main__':main()

