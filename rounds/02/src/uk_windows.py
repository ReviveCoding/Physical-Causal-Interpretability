"""Extract predeclared UK CrowdCharge windows from the publisher's single headerless ZIP."""
import hashlib,json,sys,zipfile
from pathlib import Path
import numpy as np
import pandas as pd

def digest(value):return hashlib.sha256(str(value).encode()).hexdigest()

def windows(group):
    ts=group.time.to_numpy(dtype='datetime64[s]').astype('int64')
    cur=group.current.to_numpy(float);pilot=group.pilot.to_numpy(float)
    order=np.argsort(ts,kind='stable');ts,cur,pilot=ts[order],cur[order],pilot[order]
    valid=np.r_[np.diff(ts)>0,True];ts,cur,pilot=ts[valid],cur[valid],pilot[valid]
    if len(ts)<37 or ts[-1]-ts[0]>6*86400:return None
    aa=[];target=[];masks=[];cut=[]
    wanted=ts[0]+2400
    while wanted<=ts[-1]-300:
        j=np.searchsorted(ts,wanted)
        if j>=len(ts) or ts[j]+300>ts[-1]:break
        t=ts[j];wanted=t+2700
        lower=t-2400;left=np.searchsorted(ts,lower,side='right');right=np.searchsorted(ts,t+300,side='right')
        minute=((ts[left:right]-lower-1)//60).astype(int)
        sample=np.r_[np.diff(minute)!=0,True]
        minute=minute[sample];c=cur[left:right][sample];u=pilot[left:right][sample]
        cv=np.isfinite(c)&(c>=0)&(c<=120);pv=np.isfinite(u)&(u>=0)&(u<=100)
        n=np.bincount(minute[cv]//5,minlength=9);npil=np.bincount(minute[pv]//5,minlength=9)
        if n[-1]<4 or np.any(npil[:8]<4) or not np.isfinite(pilot[j]) or not 0<=pilot[j]<=100:continue
        cc=np.bincount(minute[cv]//5,weights=c[cv],minlength=9)/np.maximum(n,1)
        pp=np.bincount(minute[pv]//5,weights=u[pv],minlength=9)/np.maximum(npil,1)
        valid=n[:8]>=4
        aa.append(np.r_[pp[:8],pilot[j],np.where(valid,cc[:8],np.nan)])
        target.append(cc[-1]);masks.append(valid);cut.append(t)
    if not aa:return None
    return ts[0],np.asarray(aa,np.float32),np.asarray(target,np.float32),np.asarray(masks),np.asarray(cut)

def main(zip_path,out):
    chunks=[];known={};num=0
    with zipfile.ZipFile(zip_path) as z,z.open(next(n for n in z.namelist() if n.lower().endswith('.csv'))) as fh:
        cols=['charger','group','time','current','pilot','server','status','transaction','local']
        for block in pd.read_csv(fh,header=None,names=cols,usecols=['charger','time','current','pilot','transaction'],dtype={'charger':'string','transaction':'string'},encoding='utf-8-sig',chunksize=160000):
            num+=len(block);ids=block.transaction.dropna().unique()
            for tx in ids:
                if tx not in known:known[tx]=int(digest('pci_v2_uk|'+tx)[:12],16)%32==0
            k=block[block.transaction.map(known).fillna(False)].copy()
            if len(k):chunks.append(k)
    df=pd.concat(chunks,ignore_index=True);df['time']=pd.to_datetime(df.time,utc=True,format='mixed',errors='coerce');df=df.dropna(subset=['time','charger','transaction'])
    for col in ['current','pilot']:df[col]=pd.to_numeric(df[col],errors='coerce')
    rows=[];ng=0
    for (dev,tx),group in df.groupby(['charger','transaction']):
        ng+=1;v=windows(group)
        if v is None:continue
        t,x,y,m,c=v;rows.append((digest('uk|'+dev+'|'+tx),digest('ukcharger|'+dev),t,x,y,m,c))
    rows.sort(key=lambda z:(z[2],z[0]))
    sid=[];xx=[];yy=[];m=[];cut=[]
    for j,row in enumerate(rows):
        xx.append(row[3]);yy.append(row[4]);m.append(row[5]);cut.append(row[6]);sid.append(np.full(len(row[4]),j,'int32'))
    np.savez_compressed(out,X=np.vstack(xx),Y=np.concatenate(yy),mask=np.vstack(m),time=np.concatenate(cut),sid=np.concatenate(sid),meta_sid=np.array([a[0] for a in rows]),meta_dev=np.array([a[1] for a in rows]),meta_start=np.array([a[2] for a in rows]),num_source_rows=num,num_selected_rows=len(df),num_selected_groups=ng,original_sha256=hashlib.file_digest(open(zip_path,'rb'),'sha256').hexdigest())
    print('rows, selected groups, eligible sessions, windows, sha256',num,ng,len(rows),len(np.concatenate(yy)),hashlib.file_digest(open(out,'rb'),'sha256').hexdigest(),flush=True)
if __name__=='__main__':main(Path(sys.argv[1]),Path(sys.argv[2]))

