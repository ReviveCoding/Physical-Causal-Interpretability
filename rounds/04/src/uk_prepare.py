"""Rebuild event-anchored and scheduled forecasts from distinct CrowdCharge transactions."""
import hashlib,tempfile,zipfile
from collections import defaultdict
from pathlib import Path
from pci4io import *
from field_models import features

def load_chunks(raw,folder):
    selected={}; total=0; kept=0
    with zipfile.ZipFile(raw) as arc,arc.open(next(v for v in arc.namelist() if v.lower().endswith('.csv'))) as src:
        names=['charger','time','current','pilot','transaction']
        full=['charger','group','time','current','pilot','server','status','transaction','local']
        for ix,part in enumerate(pd.read_csv(src,header=None,names=full,usecols=names,dtype={'charger':'string','transaction':'string'},chunksize=250000,encoding='utf-8-sig')):
            total+=len(part)
            for tx in part.transaction.dropna().unique():
                if tx not in selected:
                    h=sha('pci_v2_uk|'+tx);slot=int(h[:12],16)%32
                    selected[tx]=int(h[12:16],16)%16 if 5<=slot<=10 else -1
            shard=part.transaction.map(selected).fillna(-1);keep=shard>=0
            part=part[keep].copy();part['shard']=shard[keep]
            part['time']=pd.to_datetime(part.time,format='mixed',utc=True,errors='coerce')
            part=part.dropna(subset=['time','charger','transaction']);part['time']=part.time.astype('int64')//10**9
            for c in ['current','pilot']:part[c]=pd.to_numeric(part[c],errors='coerce').astype('float32')
            kept+=len(part)
            for s,g in part.groupby('shard'):g.drop(columns='shard').to_pickle(folder/f'{int(s):02}_{ix:03}.pkl')
    return total,kept

def windows(ts,cur,pil,clock):
    if len(ts)<37 or ts[-1]-ts[0]>6*86400:return []
    offset=30 if clock in ('scheduled30','delay120') else 0
    delayed=120 if clock=='delay120' else 0
    scheduled=((ts[0]+2400+delayed-offset+2699)//2700)*2700+offset
    wanted=ts[0]+2400 if clock=='arrival' else scheduled
    cv=np.isfinite(cur)&(cur>=0)&(cur<=120);pv=np.isfinite(pil)&(pil>=0)&(pil<=100)
    ct=ts[cv];cy=cur[cv];pt=ts[pv];py=pil[pv];out=[]
    if not len(ct) or not len(pt):return []
    while wanted<=ts[-1]-300:
        ix=np.searchsorted(ts,wanted);t=ts[ix] if clock=='arrival' else wanted;wanted=t+2700
        if t+300>ts[-1]:break
        h=t-delayed
        left,right=np.searchsorted(ts,[h-2400,h+300],side='right')
        if right<=left:continue
        minute=(ts[left:right]-(h-2400)-1)//60
        keep=np.r_[np.diff(minute)!=0,True];bins=minute[keep]//5
        c=cur[left:right][keep];p=pil[left:right][keep];vc=cv[left:right][keep];vp=pv[left:right][keep]
        n=np.bincount(bins[vc],minlength=9);pn=np.bincount(bins[vp],minlength=9)
        j=np.searchsorted(pt,h,side='right')-1
        if (not delayed and n[-1]<4) or (pn[:8]<4).any() or j<0 or (clock=='arrival' and not pv[ix]):continue
        cc=np.bincount(bins[vc],weights=c[vc],minlength=9)/np.maximum(n,1)
        pp=np.bincount(bins[vp],weights=p[vp],minlength=9)/np.maximum(pn,1)
        target=cc[-1]
        if delayed:
            l0,l1=np.searchsorted(ts,[t,t+300],side='right');mins=(ts[l0:l1]-t-1)//60
            if not len(mins):continue
            last=np.r_[np.diff(mins)!=0,True];yv=cur[l0:l1][last];yv=yv[np.isfinite(yv)&(yv>=0)&(yv<=120)]
            if len(yv)<4:continue
            target=float(yv.mean())
        cut=h-np.array([0,60,120,180]);ixc=np.searchsorted(ct,cut,side='right')-1
        ages=np.where(ixc>=0,np.minimum(cut-ct[ixc.clip(0)],3600),3600)
        vals=np.where(ixc>=0,cy[ixc.clip(0)],0)
        assert np.all(ct[ixc[ixc>=0]]<=cut[ixc>=0])
        step=np.diff(vals[::-1]);decline=np.cumprod((step[::-1]<-.1).astype(int)).sum()
        trend=np.r_[vals[2:],vals[0]-vals[2],vals[0]-vals[3],step.min(),step.max(),decline,ages[1:],min(t-pt[j],3600)]
        out.append((t,np.r_[pp[:8],py[j],np.where(n[:8]>=4,cc[:8],np.nan)],target,n[:8]>=4,
                    np.r_[ages[0]+delayed,vals[:2]],trend))
    return out

def main():
    raw=DATA/'raw/uk.zip'
    with raw.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()=='ed001d0dfe9cf59540a11f7da45e5500c7981a9acfccb2c0e6b4aae0ee4a4f42'
    by=defaultdict(list);roots=0
    with tempfile.TemporaryDirectory(dir=DATA/'raw') as directory:
        folder=Path(directory);total,kept=load_chunks(raw,folder)
        for shard in range(16):
            block=pd.concat([pd.read_pickle(p) for p in sorted(folder.glob(f'{shard:02}_*.pkl'))],ignore_index=True)
            block.sort_values(['charger','transaction','time'],kind='stable',inplace=True)
            block.drop_duplicates(['charger','transaction','time'],keep='last',inplace=True)
            for (dev,tx),g in block.groupby(['charger','transaction'],sort=False):
                roots+=1;ts=g.time.to_numpy();c=g.current.to_numpy();p=g.pilot.to_numpy();sid=sha('uk|'+dev+'|'+tx)
                for clock in (('scheduled30','delay120') if '--extra' in sys.argv else ('arrival','scheduled')):
                    rows=windows(ts,c,p,clock)
                    if rows:by[clock].append((sid,sha('ukcharger|'+dev),ts[0],rows))
            print('uk shard',shard,flush=True)
    stats={}
    for clock,records in by.items():
        records.sort(key=lambda v:(v[2],v[0]));allrows=[r for *_,lst in records for r in lst]
        ts,x,y,m,e,trend=map(np.asarray,zip(*allrows))
        ids=np.array([r[0] for r in records]);old=set()
        for oldf in [V3/'data/uk_v3.npz',V2/'data/crowdcharge_derived.npz']:
            with np.load(oldf,allow_pickle=False) as z:old.update(z['meta_sid'])
        assert not set(ids)&old
        save_npz(DATA/f'uk_{clock}.npz',X=x.astype('float32'),Y=y.astype('float32'),mask=m,time=ts,
                 extra=e.astype('float32'),trend=trend.astype('float32'),sid=np.repeat(np.arange(len(records),dtype='int32'),[len(r[3]) for r in records]),
                 meta_sid=ids,meta_dev=np.array([r[1] for r in records]),meta_start=np.array([r[2] for r in records]))
        stats[clock]=dict(sessions=len(ids),windows=len(y),devices=len(set(r[1] for r in records)),prior_id_overlap=0,
                          age_min=float(e[:,0].min()),age_max=float(e[:,0].max()),age_nonzero=int((e[:,0]>0).sum()))
    save_json(RES/('uk_clocks_extra.json' if '--extra' in sys.argv else 'uk_ingestion.json'),dict(source_rows=total,selected_rows=kept,screened_transactions=roots,clocks=stats))
if __name__=='__main__':main()
