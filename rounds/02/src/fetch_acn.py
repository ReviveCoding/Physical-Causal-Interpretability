import datetime as dt, hashlib, json, tarfile, urllib.request
from followup_io import BASE,DATA,save,hashed
def main():
    dates=json.loads((BASE/'evidence/field_split.json').read_text())['panels']
    inventory=json.loads((BASE/'input/field_inventory.json').read_text())
    selected=[]
    for site,cap in [('caltech',8000),('jpl',6500),('office_01',1000000)]:
        cutoff=dt.date.fromisoformat(dates[site]['start_utc'][:10])-dt.timedelta(days=7)
        source=[r for r in inventory if r['site']==site and r['date']<str(cutoff)]
        selected+=sorted(source,key=lambda r:hashed('pci_v2_acn|'+r['blob']))[:cap]
    (DATA/'records.json').write_text(json.dumps(selected))
    wanted={r['path']:r for r in selected}
    dest=DATA/'acn_raw';dest.mkdir(exist_ok=True)
    if (DATA.parent/'results/acn_download.json').exists() and all((dest/r['blob'][:2]/r['blob']).is_file() for r in selected):return
    url=json.loads((BASE/'evidence/field_download.json').read_text())['source']
    seen=set()
    with urllib.request.urlopen(url,timeout=180) as response,tarfile.open(fileobj=response,mode='r|gz') as ar:
        for ent in ar:
            n=ent.name.partition('/')[2]
            if n not in wanted:continue
            r=wanted[n];h=r['blob'];b=ar.extractfile(ent).read()
            assert hashlib.sha1(b'blob '+str(len(b)).encode()+bytes([0])+b).hexdigest()==h
            out=dest/h[:2]/h;out.parent.mkdir(exist_ok=True);out.write_bytes(b);seen.add(h)
    assert len(seen)==len(selected)
    save('acn_download.json',{'verified_raw':len(seen),'url':url,'ids':hashed('|'.join(sorted(seen)))})
if __name__=='__main__':main()
