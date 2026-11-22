import json,urllib.request as u,time,concurrent.futures as cf,pathlib,hashlib,zipfile,csv,io
from data import DATA,OUT,write_json
base='https://api.github.com/repos/tongxin-li/ACN-Data-Static/git/trees/'
def get(url):
    for k in range(4):
        try:
            with u.urlopen(url,timeout=24) as f:return json.load(f)
        except Exception:
            if k==3:raise
            time.sleep(k+1)
def download(x):
    pre,sha=x
    d=get(base+sha)
    return [(pre+'/'+y['path'],y['sha'],y['type'],y.get('size',0)) for y in d['tree']]
def main():
    root=pathlib.Path('/workspace/scratch/608ee328d45c/twin_archives')
    srcs={}
    for zpath in root.glob('*.zip'):
        with zipfile.ZipFile(zpath) as z:
            for n in z.namelist():
                if n.endswith(('public_trace_manifest.json','session_public_manifest.json','trace_audit.csv')):
                    by=z.read(n);h=hashlib.sha256(by).hexdigest();srcs[h]=(n,by)
    exposures=set(); sha_seen=set();dig=set();periods=[]
    for h,(n,by) in srcs.items():
        if n.endswith('csv'):
            for r in csv.DictReader(io.StringIO(by.decode('utf-8-sig'))):
                if r.get('digest'): dig.add(r['digest'])
        elif n.endswith('public_trace_manifest.json'):
            for r in json.loads(by):
                exposures.add(r['path']);sha_seen.add(r.get('git',r.get('sha','')))
        else:
            import re
            for r in json.loads(by):
                dates=re.findall(r'\d{4}-\d{2}-\d{2}',r['name'])
                if len(dates)==2:periods.append([r['site'],*dates])
    pending=[]
    for site in ('caltech','jpl','office_01'):
        d=json.loads((DATA/f'tree_{site}.json').read_text())
        pending.extend([('time series data/'+site+'/'+r['path'],r['sha']) for r in d['tree'] if r['type']=='tree'])
    files=[]
    with cf.ThreadPoolExecutor(max_workers=6) as ex:
        while pending:
            rows=[v for part in ex.map(download,pending) for v in part];pending=[(p,h) for p,h,t,z in rows if t=='tree']
            files.extend([(p,h,z) for p,h,t,z in rows if t=='blob' and p.endswith('.csv.gz')])
    import re,collections
    counts=collections.Counter(); seen=set(); records=[]
    for p,h,z in sorted(files):
        site=p.split('/')[1];date=re.search(r'\d{4}-\d{2}-\d{2}T',p)
        if not date:continue
        day=date.group(0)[:-1];prior=hashlib.sha256(('TR-F-20261120|'+p).encode()).hexdigest()[:20]
        if p in exposures or h in sha_seen or prior in dig or h in seen or any(s==site and a<=day<=b for s,a,b in periods):
            counts[site]+=1;continue
        seen.add(h);records.append(dict(path=p,blob=h,size=z,site=site,date=day))
    write_json(DATA/'field_inventory.json',records)
    write_json(OUT/'field_inventory_audit.json',dict(total=len(files),eligible_by_metadata=dict(collections.Counter(r['site'] for r in records)),prior_or_duplicate=dict(counts),prior_trace_paths=len(exposures),prior_registered_digests=len(dig),excluded_aggregate_date_ranges=periods,original_manifest_hashes=list(srcs)))
    print('inventory',len(files),len(records),dict(counts),flush=True)
if __name__=='__main__':main()

