"""Sample additional CrowdCharge transactions and compute past-only freshness features."""
import argparse,hashlib,sys,zipfile
from pathlib import Path
import numpy as np
import pandas as pd

def digest(v):return hashlib.sha256(str(v).encode()).hexdigest()

def main():
    p=argparse.ArgumentParser();p.add_argument("raw",type=Path);p.add_argument("adapter",type=Path);p.add_argument("out",type=Path);a=p.parse_args()
    sys.path.insert(0,str(a.adapter.resolve()))
    from uk_windows import windows
    with a.raw.open("rb") as f: source=hashlib.file_digest(f,"sha256").hexdigest()
    assert source=="ed001d0dfe9cf59540a11f7da45e5500c7981a9acfccb2c0e6b4aae0ee4a4f42"
    known={};blocks=[];total=0
    names=["charger","group","time","current","pilot","server","status","transaction","local"]
    with zipfile.ZipFile(a.raw) as z,z.open(next(n for n in z.namelist() if n.lower().endswith(".csv"))) as stream:
        for b in pd.read_csv(stream,header=None,names=names,usecols=["charger","time","current","pilot","transaction"],dtype={"charger":"string","transaction":"string"},encoding="utf-8-sig",chunksize=200000):
            total+=len(b)
            for tx in b.transaction.dropna().unique():
                if tx not in known:known[tx]=int(digest("pci_v2_uk|"+tx)[:12],16)%32 in (1,2,3,4)
            take=b.loc[b.transaction.map(known).eq(True)].copy()
            take["time"]=pd.to_datetime(take.time,utc=True,format="mixed",errors="coerce")
            for c in ("current","pilot"):take[c]=pd.to_numeric(take[c],errors="coerce").astype("float32")
            blocks.append(take.dropna(subset=["time","charger","transaction"]))
    df=pd.concat(blocks,ignore_index=True);del blocks
    rows=[]
    for (dev,tx),g in df.groupby(["charger","transaction"],sort=False):
        result=windows(g)
        if result is None:continue
        start,x,y,m,cut=result
        h=g.sort_values("time",kind="stable").drop_duplicates("time",keep="last")
        h=h[h.current.between(0,120)]
        ts=h.time.to_numpy(dtype="datetime64[s]").astype("int64");cur=h.current.to_numpy()
        j=np.searchsorted(ts,cut,side="right")-1
        age=np.where(j>=0,np.minimum(cut-ts[j.clip(0)],3600),3600)
        last=np.where(j>=0,cur[j.clip(0)],0)
        j2=np.searchsorted(ts,cut-60,side="right")-1
        prev=np.where(j2>=0,cur[j2.clip(0)],last)
        rows.append((digest("uk|"+dev+"|"+tx),digest("ukcharger|"+dev),start,x,y,m,cut,np.column_stack([age,last,prev])))
    rows.sort(key=lambda r:(r[2],r[0]))
    np.savez_compressed(a.out,X=np.vstack([r[3] for r in rows]),Y=np.concatenate([r[4] for r in rows]),mask=np.vstack([r[5] for r in rows]),time=np.concatenate([r[6] for r in rows]),extra=np.vstack([r[7] for r in rows]).astype("float32"),sid=np.repeat(np.arange(len(rows),dtype="int32"),[len(r[4]) for r in rows]),meta_sid=[r[0] for r in rows],meta_dev=[r[1] for r in rows],meta_start=[r[2] for r in rows],source_rows=total,raw_sha=source)
    print(len(rows),sum(len(r[4]) for r in rows),a.out.stat().st_size,flush=True)
if __name__=="__main__":main()
