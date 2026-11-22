from pathlib import Path
import json,urllib.request,tarfile,hashlib,time,shutil
from data import OUT,DATA,write_json
def main():
    dest=DATA/'field_raw';dest.mkdir(exist_ok=True)
    url='https://codeload.github.com/tongxin-li/ACN-Data-Static/tar.gz/abb7cf15cc7108913e965d4375cc7270d532b65f'
    manifest={x['path']:x for x in json.loads((DATA/'field_inventory.json').read_text())}
    count=0;good=0
    with urllib.request.urlopen(url,timeout=110) as response,tarfile.open(fileobj=response,mode='r|gz') as ar:
        for entry in ar:
            if not entry.isfile():continue
            name=entry.name.partition('/')[2]
            if name not in manifest:continue
            row=manifest[name];h=row['blob'];count+=1
            p=dest/h[:2]/h
            if p.is_file():good+=1;continue
            b=ar.extractfile(entry).read()
            if h!=hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest():raise ValueError(name)
            p.parent.mkdir(exist_ok=True);p.write_bytes(b);good+=1
            if count%5000==0:print(count,flush=True)
    write_json(OUT/'field_download.json',{'source':url,'matching_inventory':len(manifest),'blob_verified':good,'complete':good==len(manifest)})
    print('written',good,flush=True)
if __name__=='__main__':main()

