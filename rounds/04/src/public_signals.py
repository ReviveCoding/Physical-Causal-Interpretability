import zipfile,tempfile
from pci4io import *
def main():
    by={};events=[];nrows=0
    full=['charger','group','time','current','pilot','server','status','transaction','local']
    with tempfile.TemporaryDirectory(dir=DATA) as tmp:
        folder=Path(tmp)
        with zipfile.ZipFile(DATA/'raw/uk.zip') as arc,arc.open(arc.namelist()[0]) as src:
            for i,f in enumerate(pd.read_csv(src,header=None,names=full,usecols=['charger','time','pilot','server','transaction'],dtype={'charger':'string','transaction':'string'},chunksize=300000)):
                for tx in f.transaction.dropna().unique():
                    if tx not in by:
                        h=sha('pci_v2_uk|'+tx);by[tx]=int(h[12:16],16)%12 if int(h[:12],16)%32 in (11,12) else -1
                shard=f.transaction.map(by).fillna(-1);f=f[shard>=0].copy();f['shard']=shard[shard>=0];nrows+=len(f)
                f['time']=pd.to_datetime(f.time,format='mixed',utc=True,errors='coerce');f=f.dropna(subset=['time','charger','transaction'])
                f['time']=f.time.astype('int64')//10**9
                for k in ['pilot','server']:f[k]=pd.to_numeric(f[k],errors='coerce')
                for j,g in f.groupby('shard'):g.to_pickle(folder/f'{int(j):02}_{i:03}.pkl')
        sessions=0
        for j in range(12):
            f=pd.concat([pd.read_pickle(p) for p in folder.glob(f'{j:02}_*.pkl')]).sort_values(['charger','transaction','time'],kind='stable').drop_duplicates(['charger','transaction','time'],keep='last')
            for (dv,tx),q in f.groupby(['charger','transaction'],sort=False):
                sessions+=1
                q=q[q.pilot.between(0,100)&q.server.between(0,100)]
                if len(q)<3:continue
                t=q.time.to_numpy();s=q.server.to_numpy();p=q.pilot.to_numpy();gap=np.diff(t)
                onset=np.flatnonzero((s[2:]<=s[1:-1]-2)&(abs(s[1:-1]-s[:-2])<=.5)&(abs(p[1:-1]-s[1:-1])<=.5)&(gap[1:]<=90)&(gap[:-1]<=90))+2
                for k in onset:
                    lag=None;end=0
                    for u in range(k,len(t)):
                        if t[u]-t[k]>300 or (u>k and (t[u]-t[u-1]>90 or abs(s[u]-s[k])>.5)):break
                        end=t[u]-t[k]
                        if abs(p[u]-s[k])<=.5:lag=int(end);break
                    events.append(dict(session=sha('uk|'+dv+'|'+tx),device=sha('ukcharger|'+dv),utc=int(t[k]),old=s[k-1],new=s[k],interpreted_at_zero=p[k],lag=lag,followed_s=end))
    rows=pd.DataFrame(events,columns=['session','device','utc','old','new','interpreted_at_zero','lag','followed_s'])
    rows.to_csv(RES/'uk_allocation_events.csv.gz',index=False)
    save_json(RES/'uk_allocation_summary.json',dict(scanned_rows=nrows,transactions=sessions,events=len(rows),
             event_sessions=rows.session.nunique(),event_devices=rows.device.nunique(),matched_first=int((rows.lag==0).sum()),
             matched_later=int((rows.lag>0).sum()),not_matched_before_censor=int(rows.lag.isna().sum()),
             later_delay_values=rows.loc[rows.lag>0,'lag'].value_counts().to_dict()))
if __name__=='__main__':main()
