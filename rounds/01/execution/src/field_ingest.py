import csv,json,hashlib,warnings,collections,math,itertools,glob
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np,pandas as pd
from data import DATA,OUT,write_json,digest,sha
warnings.filterwarnings("ignore")
def prep(rec):
    p=DATA/'field_raw'/rec['blob'][:2]/rec['blob']
    try:
        df=pd.read_csv(p,compression='gzip',usecols=[0,1,2])
        if not {'Actual Pilot (A)','Charging Current (A)'}<=set(df):return 'missing_columns',None
        dt=pd.to_datetime(df.iloc[:,0],utc=True,format='mixed',errors='coerce')
        valid=dt.notna().to_numpy();ts=dt.astype('int64').to_numpy()[valid]/1e9
        cur=pd.to_numeric(df['Charging Current (A)'],errors='coerce').to_numpy()[valid]
        pil=pd.to_numeric(df['Actual Pilot (A)'],errors='coerce').to_numpy()[valid]
        if len(ts)<3:return 'short',None
        idx=np.argsort(ts,kind='stable');ts,cur,pil=ts[idx],cur[idx],pil[idx]
        idx=np.r_[np.diff(ts)>0,True];ts,cur,pil=ts[idx],cur[idx],pil[idx]
        if ts[-1]-ts[0]<2700:return 'less_than_45min',None
        if ts[-1]-ts[0]>6*86400:return 'clock_outlier',None
        pvalid=np.isfinite(pil)&(pil>=0)&(pil<=100)
        if not pvalid.any():return 'no_issued_pilot',None
        cvalid=np.isfinite(cur)&(cur>=0)&(cur<=120)
        if not cvalid.any():return 'no_meter',None
        # Piecewise-constant readings give credit only for observed time; stop credit at 24 s.
        end=np.minimum(np.r_[ts[1:],ts[-1]],ts+24)
        total_len=end-ts
        def integration(values,ok):
            val=np.where(ok,values,0);area=np.r_[0,np.cumsum(val*total_len)]
            def at(q):
                i=(np.searchsorted(ts,q,side='right')-1).clip(0,len(ts)-1)
                return area[i]+val[i]*np.maximum(0,np.minimum(q,end[i])-ts[i])
            return lambda bins:np.diff(at(bins))
        amp=integration(cur,cvalid);cc=integration(np.ones(len(ts)),cvalid)
        pp=integration(pil,pvalid);pc=integration(np.ones(len(ts)),pvalid)
        valid_t=ts[pvalid];valid_p=pil[pvalid];dates=[];xx=[];yy=[];masks=[];nmissing=0
        nxt=ts[0]+2400
        gapsum=0; possible=0
        while nxt<=ts[-1]-300:
            j=np.searchsorted(valid_t,nxt)
            if j>=len(valid_t) or valid_t[j]+300>ts[-1]:break
            t=valid_t[j];nxt=t+2700
            edges=t+np.arange(-8,2)*300;nc=cc(edges);npil=pc(edges);possible+=1
            if nc[-1]<240 or (npil[:8]<240).any():continue
            active=nc[:8]>=240
            hist=amp(edges)[:8]/np.maximum(nc[:8],1)
            histpil=pp(edges)[:8]/np.maximum(npil[:8],1)
            xx.append(np.r_[histpil,valid_p[j],np.where(active,hist,np.nan)])
            yy.append(amp(edges)[-1]/nc[-1]);masks.append(active);dates.append(t)
        if not xx:return 'no_eligible_window',None
        # Same site/station and connection time within 30s identifies redownloaded sessions.
        station=rec['path'].rsplit('/',1)[0];t0=ts[0]
        key=hashlib.sha256((station+'|'+str(round(t0/30))).encode()).hexdigest()
        ident=hashlib.sha256((rec['site']+'|'+rec['blob']).encode()).hexdigest()
        return 'ok',(ident,key,t0,np.array(xx,np.float32),np.array(yy,np.float32),np.array(masks),np.array(dates))
    except Exception as e:return 'error_'+type(e).__name__,None
def main():
    if not (OUT/'field_download.json').exists():raise RuntimeError("requires verified archive")
    recs=json.loads((DATA/'field_inventory.json').read_text())
    count=collections.defaultdict(collections.Counter);eligible=collections.defaultdict(list);sigs=set()
    with ProcessPoolExecutor(max_workers=4) as ex:
        for i,(r,(reason,v)) in enumerate(zip(recs,ex.map(prep,recs,chunksize=28))):
            site=r['site']
            if v is not None:
                if v[1] in sigs:reason='near_duplicate'
                else:sigs.add(v[1]);eligible[site].append(v)
            count[site][reason]+=1
            if i%10000==0:print('processed',i,flush=True)
    summary={}
    for site,rows in eligible.items():
        rows.sort(key=lambda z:(z[2],z[0]));n=math.ceil(.2*len(rows));keep=rows[-n:]
        ss=np.concatenate([np.repeat(k[0],len(k[4])) for k in keep])
        path=DATA/('field_final_'+site+'.npz')
        np.savez_compressed(path,session=ss,X=np.vstack([k[3] for k in keep]),Y=np.concatenate([k[4] for k in keep]),mask=np.vstack([k[5] for k in keep]),time=np.concatenate([k[6] for k in keep]))
        summary[site]=dict(eligible_sessions=len(rows),latest_sessions=n,windows=len(ss),start_utc=pd.Timestamp(keep[0][2],unit='s',tz='UTC').isoformat(),end_utc=pd.Timestamp(keep[-1][2],unit='s',tz='UTC').isoformat(),file_sha256=sha(path),id_hash=digest(*[r[0] for r in keep]))
    write_json(OUT/'field_split.json',dict(screened_counts={k:dict(v) for k,v in count.items()},panels=summary))
    print('field split complete',flush=True)
if __name__=='__main__':main()

