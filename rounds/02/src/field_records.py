import json,collections, re
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from followup_io import BASE,DATA,RES,save,hashed
import field_ingest
field_ingest.DATA=DATA

def store_records(name, rows):
    meta=[];xx=[];yy=[];mask=[];cut=[];session=[]
    for j,(sid,device,start,features,outcome,m,t) in enumerate(rows):
        meta.append(dict(session=sid,device=device,start=float(start),last=float(max(t)+300),n=len(t)))
        xx.append(features);yy.append(outcome);mask.append(m);cut.append(t);session.append(np.full(len(t),j,dtype='int32'))
    assert len({r['session'] for r in meta})==len(meta)
    np.savez_compressed(DATA/(name+'.npz'),X=np.vstack(xx),Y=np.concatenate(yy),mask=np.vstack(mask),time=np.concatenate(cut),sid=np.concatenate(session))
    (DATA/(name+'_sessions.json')).write_text(json.dumps(meta))
    return len(meta),sum(map(len,yy))

def main():
    assert (RES/'acn_download.json').exists()
    if not (DATA/'field_raw').exists():(DATA/'field_raw').symlink_to('acn_raw',target_is_directory=True)
    sel=sorted(json.loads((DATA/'records.json').read_text()),key=lambda r:r['path'])
    old=set()
    for f in (BASE/'input').glob('field_final_*.npz'):
        with np.load(f) as a:old.update(a['session'])
    rows=collections.defaultdict(list);counts=collections.Counter();seen=set()
    with ProcessPoolExecutor(max_workers=2) as ex:
        for r,(reason,v) in zip(sel,ex.map(field_ingest.prep,sel,chunksize=40)):
            if v is not None:
                sid,key,t0,x,y,m,t=v;assert sid not in old
                if key in seen:reason='near_duplicate'
                else:
                    seen.add(key);dev=r['path'].split('/')[-1].split('-20')[0]
                    rows[r['site']].append((sid,hashed(r['site']+'|'+dev),t0,x,y,m,t))
            counts[(r['site'],reason)]+=1
    a={s:store_records(s,sorted(v,key=lambda k:(k[2],k[0]))) for s,v in rows.items()}
    save('field_ingestion.json',{'new':a,'screen':{'/'.join(k):v for k,v in counts.items()},'prior_session_intersection':0})
    print(a,flush=True)
if __name__=='__main__':main()
