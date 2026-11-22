"""Independently sample not-previously-inventoried public ACN files and replay fixed rules."""
import re,tarfile,heapq,hashlib,collections
from concurrent.futures import ThreadPoolExecutor
from pci4io import *
import us_prepare,field_ingest,field
import joblib

def stamp(name):
    v=re.search(r'-(20\d\d-\d\d-\d\d)T(\d\d)-(\d\d)-(\d\d)',name)
    if v is None:return None
    ts=pd.Timestamp(v[1]+' '+':'.join(v.groups()[1:]),tz='UTC').timestamp()
    return name.rsplit('/',1)[-1].split('-20')[0],ts

def main():
    old=json.loads((BASE/'input/field_inventory.json').read_text())+json.loads((V2/'data/records.json').read_text())+json.loads((V3/'data/us_candidates.json').read_text())
    paths={r['path'] for r in old};blobs={r['blob'] for r in old}
    oldkeys={(r['site'],a[0],round(a[1]/30)) for r in old if (a:=stamp(r['path']))}
    sites=('caltech','jpl','office_01');split=json.loads((V3/'results/us_splits.json').read_text());dead={}
    for site in sites:
        with np.load(V3/'data'/f'{site}.npz') as z:
            m=np.isin(z['meta_sid'],split[site+'_later_same']['test']); dead[site]=float(z['meta_start'][m].max())
    folder=DATA/'field_raw';folder.mkdir(exist_ok=True);pools=collections.defaultdict(list);counts=collections.Counter()
    if '--cached' in sys.argv and (DATA/'us_sources.json').exists():
        selected=json.loads((DATA/'us_sources.json').read_text());counts.update(json.loads((DATA/'us_counts.json').read_text()) if (DATA/'us_counts.json').exists() else {})
    else:
        with tarfile.open(DATA/'raw/us.tar.gz','r|gz') as tar:
            for entry in tar:
                name=entry.name.partition('/')[2];bits=name.split('/')
                if not(entry.isfile() and len(bits)==4 and bits[0]=='time series data' and name.endswith('.csv.gz')):continue
                site=bits[1];tag=stamp(name)
                if site not in sites or tag is None or name in paths:continue
                if (site,tag[0],round(tag[1]/30)) in oldkeys:continue
                when='future' if tag[1]>dead[site] else 'overlap_calendar';counts[site+'_'+when]+=1
                rank=int(sha('pci4_us|'+name)[:14],16);heap=pools[(site,when)];lim=2400 if when=='future' else 1200
                if len(heap)>=lim and rank>=-heap[0][0]:continue
                data=tar.extractfile(entry).read();blob=hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest()
                if blob in blobs:continue
                if len(heap)>=lim:heapq.heappop(heap)
                dest=folder/blob[:2]/blob;dest.parent.mkdir(exist_ok=True)
                if not dest.exists():dest.write_bytes(data)
                heapq.heappush(heap,(-rank,name,blob))
        selected=[dict(site=site,when=when,path=name,blob=blob) for (site,when),lst in sorted(pools.items()) for _,name,blob in sorted(lst,reverse=True)]
        if '--index-only' in sys.argv:
            assert selected==json.loads((DATA/'us_sources.json').read_text())
            save_json(DATA/'us_counts.json',counts)
            report=json.loads((RES/'us_ingestion.json').read_text());report['unused_source_counts']=counts
            save_json(RES/'us_ingestion.json',report);return
        save_json(DATA/'us_sources.json',selected)
        save_json(DATA/'us_counts.json',counts)
    us_prepare.DATA=DATA;field_ingest.DATA=DATA;screen=collections.Counter();acc=collections.defaultdict(list);seen=set()
    oldids=set();older_actual={}
    for site in sites:
        with np.load(BASE/'input'/f'field_final_{site}.npz') as z:oldids.update(z['session'])
        with np.load(V3/'data'/f'{site}.npz') as z:
            oldids.update(z['meta_sid'])
            for dv,t in zip(z['meta_dev'],z['meta_start']):older_actual.setdefault((site,dv),[]).append(t)
        for rec in json.loads((V2/'data'/f'{site}_sessions.json').read_text()):oldids.add(rec['session'])
    for key in older_actual:older_actual[key]=np.sort(older_actual[key])
    def parse(r):return us_prepare.extract((r,False))
    if selected:
        for ordinal,rec in enumerate(selected):
            why,row=parse(rec)
            if ordinal%400==0:print('US parsed',ordinal,len(selected),flush=True)
            site=rec['site'];when=rec['when']
            if row is not None:
                site,sid,key,dv,start,_,*rest=row;st=stamp(rec['path'])[0]
                if sid in oldids or key in seen or any((site,st,round(start/30)+d) in oldkeys for d in (-1,0,1)):why='prior_or_duplicate'
                elif (site,dv) in older_actual and np.min(abs(older_actual[(site,dv)]-start))<=30:why='prior_actual_clock'
                else:
                    seen.add(key)
                    when='future' if start>dead[site] else 'overlap_calendar'
                    acc[site,when].append((sid,dv,start,*rest))
            screen[site+'_'+when+'_'+why]+=1
    summary={}
    for (site,when),rows in sorted(acc.items()):
        rows.sort(key=lambda r:(r[2],r[0]));name=site+'_'+when
        data=dict(meta_sid=np.array([r[0] for r in rows]),meta_dev=np.array([r[1] for r in rows]),meta_start=np.array([r[2] for r in rows]),sid=np.repeat(np.arange(len(rows)),[len(r[4]) for r in rows]),X=np.vstack([r[3] for r in rows]),Y=np.concatenate([r[4] for r in rows]),mask=np.vstack([r[5] for r in rows]),time=np.concatenate([r[6] for r in rows]),extra=np.vstack([r[7] for r in rows]))
        save_npz(DATA/(name+'.npz'),**data);summary[name]=[len(rows),len(data['Y']),int(rows[0][2]),int(rows[-1][2])]
    save_json(RES/'us_ingestion.json',dict(prior_last=dead,unused_source_counts=counts,examined=len(selected),screen=screen,panels=summary,prior_session_overlap=0))
if __name__=='__main__':main()
