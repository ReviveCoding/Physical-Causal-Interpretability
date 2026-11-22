import sys, subprocess,json,collections,re,hashlib,os
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np,pandas as pd
from data5 import DATA,RES,ROOT,savej,sha
import legacy_data
EXT=ROOT.parent/'r5_external'; REPO=ROOT.parent/'pc5_work/acn_full.git';RAW=ROOT.parent/'pc5_work/field_temp'
def parse_record(rec):return PARSER.prep(rec)
def stamp(name):
    v=re.search(r'-(20\d\d-\d\d-\d\d)T(\d\d)-(\d\d)-(\d\d)',name)
    if v is None:return None
    st=pd.Timestamp(v[1]+' '+':'.join(v.groups()[1:]),tz='UTC').timestamp()
    return name.rsplit('/',1)[-1].split('-20')[0],round(st/30)
def main():
    RAW.mkdir(parents=True,exist_ok=True); content=RAW/'field_raw';content.mkdir(exist_ok=True)
    prior=[]
    for pattern in ('field_inventory.json','us_candidates.json','us_sources.json'):
        path=next(EXT.rglob(pattern));prior.extend(json.loads(path.read_text()))
    ph={r['blob'] for r in prior}; paths={r['path'] for r in prior};k0={(r['site'],*a) for r in prior if (a:=stamp(r['path']))}
    ls=subprocess.check_output(['git','-C',str(REPO),'ls-tree','-r','HEAD','time series data']).decode().splitlines();candidates=[];seen=set()
    for l in ls:
        meta,name=l.split('\t',1);h=meta.split()[-1]
        if not name.endswith('.csv.gz') or name in paths or h in ph or h in seen:continue
        a=stamp(name);site=name.split('/')[1]
        if not a or any((site,a[0],a[1]+dy) in k0 for dy in (-1,0,1)):continue
        candidates.append(dict(path=name,blob=h,site=site));seen.add(h)
    savej(RES/'acn_inventory.json',{'repo_commit':subprocess.check_output(['git','-C',str(REPO),'rev-parse','HEAD']).decode().strip(),'prior_source_blobs':len(ph),'unused_candidates':dict(collections.Counter(r['site'] for r in candidates))})
    objects=[r['blob'] for r in candidates if not (content/r['blob'][:2]/r['blob']).is_file()]
    for s in range(0,len(objects),700):
        hs=objects[s:s+700]
        proc=subprocess.Popen(['git','-C',str(REPO),'cat-file','--batch'],stdin=subprocess.PIPE,stdout=subprocess.PIPE)
        for h in hs:
            proc.stdin.write((h+'\n').encode());proc.stdin.flush();head=proc.stdout.readline().split()
            assert head[0].decode()==h and head[1]==b'blob';b=proc.stdout.read(int(head[2]));assert proc.stdout.read(1)==b'\n'
            assert hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()==h
            path=content/h[:2]/h;path.parent.mkdir(exist_ok=True);path.write_bytes(b)
        proc.stdin.close();proc.wait();print('download',s+len(hs),len(objects),flush=True)
    sys.path.insert(0,str(next(EXT.rglob('field_ingest.py')).parent));import field_ingest
    field_ingest.DATA=RAW
    # Explicit ns conversion protects the archived parser from pandas 3 datetime unit changes.
    from types import ModuleType
    code=Path(field_ingest.__file__).read_text().replace("dt.astype('int64')","dt.dt.as_unit('ns').astype('int64')")
    global PARSER
    module=ModuleType('acn_parser');exec(compile(code,'field_ingest_H8','exec'),module.__dict__);module.DATA=RAW;PARSER=module
    results=collections.defaultdict(list);screen=collections.Counter();keys=set()
    previous_ids=set(); previous_times=collections.defaultdict(list)
    for folder in [EXT/'r1',EXT/'r2',EXT/'r3',EXT/'r4']:
        for path in folder.rglob('*.npz'):
            if not any(t in path.name for t in ['caltech','jpl','office_01']):continue
            site=next(t for t in ['caltech','jpl','office_01'] if t in path.name)
            with np.load(path,allow_pickle=False) as archive:
                if 'meta_sid' in archive:
                    previous_ids.update(archive['meta_sid'].tolist())
                    if {'meta_dev','meta_start'}<=set(archive.files):
                        for dv,st in zip(archive['meta_dev'],archive['meta_start']):previous_times[site,str(dv)].append(st)
                elif 'session' in archive:previous_ids.update(archive['session'].tolist())
    for group in previous_times:previous_times[group]=np.sort(previous_times[group])
    import multiprocessing as mp
    with mp.get_context('fork').Pool(3) as pool:
        for ordinal,(rec,(why,row)) in enumerate(zip(candidates,pool.imap(parse_record,candidates,chunksize=24))):
            if ordinal%2000==0:print('parsed',ordinal,len(candidates),flush=True)
            if row is None:screen[why]+=1;continue
            sid,key,start,x,y,mask,cut=row;site=rec['site'];device=sha((site+'|'+rec['path'].rsplit('/',1)[-1].split('-20')[0]).encode())
            times=previous_times.get((site,device),np.empty(0));index=np.searchsorted(times,start)
            if sid in previous_ids or np.any(np.abs(times[max(0,index-1):index+1]-start)<=30):
                screen['prior_actual_id_or_device_time']+=1;continue
            if key in keys:screen['within_near_duplicate']+=1;continue
            keys.add(key);results[site].append((start,sid,device,x,y,mask,cut))
    report={'screen':dict(screen),'checked_prior_session_ids':len(previous_ids),'checked_prior_device_time_keys':len(previous_times),'sites':{}}
    for site,rows in results.items():
        rows.sort(key=lambda v:(v[0],v[1]));n=len(rows);rows=rows[-int(np.ceil(n*.2)):]
        path=DATA/('acn_'+site+'.npz');np.savez_compressed(path,meta_start=[r[0] for r in rows],meta_sid=[r[1] for r in rows],meta_dev=[r[2] for r in rows],sid=np.repeat(np.arange(len(rows)),[len(r[4]) for r in rows]),X=np.vstack([r[3] for r in rows]),Y=np.concatenate([r[4] for r in rows]),mask=np.vstack([r[5] for r in rows]),time=np.concatenate([r[6] for r in rows]))
        report['sites'][site]={'eligible':n,'holdout':len(rows),'devices':len({r[2] for r in rows}),'file_sha256':sha(path.read_bytes())}
    savej(RES/'acn_acquisition.json',report)
if __name__=='__main__':main()
