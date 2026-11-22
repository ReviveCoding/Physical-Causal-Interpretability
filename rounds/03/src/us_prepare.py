import collections,json
from concurrent.futures import ProcessPoolExecutor
import numpy as np,pandas as pd
from pci3_io import BASE,V2,DATA,RES,sha,save
import field_ingest

def extract(item):
    rec,old=item
    field_ingest.DATA=V2/"data" if old else DATA
    why,row=field_ingest.prep(rec)
    if row is None:return why,None
    sid,key,start,x,y,mask,cut=row
    path=field_ingest.DATA/"field_raw"/rec["blob"][:2]/rec["blob"]
    b=pd.read_csv(path,compression="gzip",usecols=[0,1,2])
    t=pd.to_datetime(b.iloc[:,0],utc=True,format="mixed",errors="coerce")
    df=pd.DataFrame(dict(t=t,c=pd.to_numeric(b["Charging Current (A)"],errors="coerce"),
                         p=pd.to_numeric(b["Actual Pilot (A)"],errors="coerce"))).dropna(subset=["t"]).sort_values("t",kind="stable").drop_duplicates("t",keep="last")
    def history(name,high,offsets):
        z=df[df[name].between(0,high)];ts=z.t.astype("int64").to_numpy()/1e9
        tick=cut[:,None]-np.array(offsets);j=np.searchsorted(ts,tick,side="right")-1
        age=np.where(j>=0,np.minimum(tick-ts[j.clip(0)],3600),3600)
        value=np.where(j>=0,z[name].to_numpy()[j.clip(0)],0)
        return value,age,ts,z[name].to_numpy()
    curr,age,_,_=history("c",120,[0,60])
    limits,stale,pt,pv=history("p",100,[0,30,60,120,300])
    changes=pt[np.r_[True,np.abs(np.diff(pv))>.5]]
    ix=np.searchsorted(changes,cut,side="right")-1
    since=np.where(ix>=0,np.minimum(cut-changes[ix.clip(0)],86400),86400)
    limits=np.where(stale<=24,limits,x[:,8,None])
    extra=np.column_stack([age[:,0],curr[:,0],curr[:,1],limits,stale,since]).astype("float32")
    device=sha(rec["site"]+"|"+rec["path"].rsplit("/",1)[-1].split("-20")[0])
    return "ok",(rec["site"],sid,key,device,start,old,x,y,mask,cut,extra)

def main():
    if not (DATA/"field_raw").exists():(DATA/"field_raw").symlink_to("acn",target_is_directory=True)
    assert (RES/"us_download.json").is_file()
    news=json.loads((DATA/"us_candidates.json").read_text())
    olddata=json.loads((V2/"data/records.json").read_text())
    oldfinal=set()
    for f in (BASE/"input").glob("field_final_*.npz"):oldfinal.update(np.load(f)["session"])
    v2ids=set();dev=set()
    for s in ["caltech","jpl","office_01"]:
        v2ids.update(q["session"] for q in json.loads((V2/"data"/(s+"_sessions.json")).read_text()))
        dev.update(json.loads((V2/"results/field_splits.json").read_text())[s+"_held_out_site"]["test"])
    old=[r for r in olddata if sha(r["site"]+"|"+r["blob"]) in v2ids-dev]
    items=[(r,True) for r in old]+[(r,False) for r in news]
    by=collections.defaultdict(list);counts=collections.Counter();keys=set()
    with ProcessPoolExecutor(max_workers=3) as pool:
        for why,row in pool.map(extract,items,chunksize=15):
            counts[why]+=1
            if row is None:continue
            site,sid,key,device,start,old,*rest=row
            if key in keys:continue
            if not old:assert sid not in v2ids and sid not in oldfinal
            keys.add(key);by[site].append(row)
    for site,rows in by.items():
        rows.sort(key=lambda v:(v[4],v[1]))
        np.savez_compressed(DATA/(site+".npz"),X=np.vstack([r[6] for r in rows]),Y=np.concatenate([r[7] for r in rows]),mask=np.vstack([r[8] for r in rows]),time=np.concatenate([r[9] for r in rows]),extra=np.vstack([r[10] for r in rows]),
                 sid=np.repeat(np.arange(len(rows),dtype="int32"),[len(r[7]) for r in rows]),meta_sid=[r[1] for r in rows],meta_dev=[r[3] for r in rows],meta_start=[r[4] for r in rows],meta_old=[r[5] for r in rows])
    save(RES/"us_ingestion.json",{"screen":dict(counts),"sites":{s:{"eligible":len(v),"fresh":sum(not r[5] for r in v)} for s,v in by.items()},
            "timing_fields":{"meter_observation":"published timestamp","actual_pilot_observation":"published timestamp","command_issued":None,"command_received":None,"actuator_applied":None}})
if __name__=="__main__":main()
