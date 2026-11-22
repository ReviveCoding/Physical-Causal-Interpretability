from field6 import *
from uk_source import fetch,dest
import zipfile,hashlib
from collections import defaultdict
from types import SimpleNamespace
raw=fetch();R4=field5.R4
dir0=dest/'shards';dir0.mkdir(exist_ok=True)
code=(R4/'src/uk_prepare.py').read_text();fn=code[code.index('def windows'):code.index('def main')]
env={'np':np};exec(fn,env);wx=env['windows'];exec(fn.replace('    return out','        return out\n    return out'),env);one=env['windows']
def sha1(v):return hashlib.sha256(v.encode()).hexdigest()
def shards():
 if (dir0/'done').exists():return
 fields=['charger','group','time','current','pilot','server','status','transaction','local']
 with zipfile.ZipFile(raw) as z,z.open(next(f for f in z.namelist() if f.lower().endswith('.csv'))) as stream:
  for i,p in enumerate(pd.read_csv(stream,names=fields,usecols=['charger','transaction','time','current','pilot'],dtype={'charger':'string','transaction':'string'},chunksize=300000,encoding='utf-8-sig')):
   p=p.dropna(subset=['charger','transaction','time']).copy();p['time']=pd.to_datetime(p.time,format='mixed',utc=True,errors='coerce');p=p.dropna(subset=['time']);p['time']=p.time.dt.as_unit('ns').astype('int64')//10**9
   for col in ['current','pilot']:p[col]=pd.to_numeric(p[col],errors='coerce').astype('float32')
   for j,g in p.groupby(pd.util.hash_pandas_object(p.transaction,index=False).to_numpy()%16):g.to_pickle(dir0/f'{j:02}_{i:03}.pkl')
 (dir0/'done').touch()
def main():
 shards();seen=set();timekeys=defaultdict(list)
 for zpath in (BASE/'r5_external').rglob('*.npz'):
  if not ('crowd' in zpath.name or 'uk' in zpath.name.lower()):continue
  with np.load(zpath) as z:
   if 'meta_sid' in z:
    seen.update(z['meta_sid'].tolist())
    if {'meta_dev','meta_start'}<=set(z):
     for dv,t in zip(z['meta_dev'],z['meta_start']):timekeys[str(dv)].append(t)
 for k in timekeys:timekeys[k]=np.sort(timekeys[k])
 keepids={};used=collections.Counter();allrec=[];sessions=0
 def groups(j):
  p=pd.concat([pd.read_pickle(f) for f in sorted(dir0.glob(f'{j:02}_*.pkl'))],ignore_index=True);p.sort_values(['charger','transaction','time'],kind='stable',inplace=True);p.drop_duplicates(['charger','transaction','time'],keep='last',inplace=True)
  for (dev,tx),g in p.groupby(['charger','transaction'],sort=False):
   sid=sha1('uk|'+dev+'|'+tx);device=sha1('ukcharger|'+dev);t=g.time.to_numpy();yield sid,device,t,g.current.to_numpy(),g.pilot.to_numpy()
 # Group IDs and device starts are used only for historical overlap and near-duplicate rejection.
 for j in range(16):
  for sid,dv,t,c,p in groups(j):
   sessions+=1
   if sid in seen:used['prior_id']+=1;continue
   old=timekeys.get(dv,[]);ix=np.searchsorted(old,t[0]);neighbors=np.array(old[max(0,ix-1):ix+1])
   if (abs(neighbors-t[0])<=30).any():used['prior_device_time']+=1;continue
   if one(t,c,p,'arrival'):allrec.append((int(t[0]),sid,dv,j))
  print('eligibility',j,len(allrec),flush=True)
 accepted=[];last={}
 for t,sid,dv,j in sorted(allrec):
  if dv in last and t-last[dv]<=30:used['near_dup']+=1;continue
  last[dv]=t;accepted.append((t,sid,dv,j))
 selected=accepted[-int(np.ceil(.2*len(accepted))):];members={s for t,s,d,j in selected};values=[]
 for j in range(16):
  for sid,dv,t,c,p in groups(j):
   if sid in members:
    rows=wx(t,c,p,'arrival');values.append((sid,dv,rows))
 assert len(values)==len(members)
 ss=np.concatenate([np.full(len(v),s) for s,d,v in values]);dd=np.concatenate([np.full(len(v),d) for s,d,v in values])
 ts,X,y,mask,e,trend=map(np.asarray,zip(*(x for s,d,rows in values for x in rows)))
 # Legacy R3 forecast with exactly the same cutoff information and archived feature definition.
 from field_extra6 import frozen_uk
 legacy=frozen_uk(X,mask,e)
 np.savez_compressed(fielddir/'uk_independent.npz',X=X.astype('f'),Y=y,mask=mask,time=ts,sid=ss,device=dd,extra=e)
 summary('UK_independent',X,mask,y,ss,dd,ts,{'R3frozen':legacy});pd.DataFrame(metrics).to_csv(fielddir/'uk_metrics.csv',index=False);pd.DataFrame(contr).to_csv(fielddir/'uk_contrasts.csv',index=False)
 write(fielddir/'uk_independent_eligibility.json',dict(source_sha=sha(raw),scanned=sessions,previous_ids=len(seen),removed=used,eligible=len(accepted),final_sessions=len(selected),devices=len(set(dd)),windows=len(y),spec='new transactions, most recent 20%, observed pilot or carry-forward; no independent linked P or issuance timestamps'))
if __name__=='__main__':main()

