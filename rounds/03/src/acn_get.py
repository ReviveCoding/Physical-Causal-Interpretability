import datetime, hashlib,json,tarfile,urllib.request
from pci3_io import BASE,V2,DATA,RES,save,sha
import numpy as np

def main():
    inv=json.loads((BASE/"input/field_inventory.json").read_text())
    v2rows=json.loads((V2/"data/records.json").read_text())
    used={s["blob"] for s in v2rows}
    dates=json.loads((BASE/"evidence/field_split.json").read_text())["panels"]
    new=[]
    for site,cap in [("caltech",6500),("jpl",4200),("office_01",1000000)]:
        limit=dates[site]["start_utc"][:10]
        rows=[r for r in inv if r["site"]==site and r["date"]<limit and r["blob"] not in used]
        new.extend(sorted(rows,key=lambda r:sha("pci_v3_raw|"+r["blob"]))[:cap])
    save(DATA/"us_candidates.json",new)
    root=DATA/"acn";root.mkdir(exist_ok=True)
    needed={r["path"]:r for r in new if not (root/r["blob"][:2]/r["blob"]).exists()}
    if needed:
        src=json.loads((BASE/"evidence/field_download.json").read_text())["source"]
        with urllib.request.urlopen(src,timeout=180) as stream,tarfile.open(fileobj=stream,mode="r|gz") as ar:
            for ent in ar:
                name=ent.name.partition("/")[2]
                if name not in needed:continue
                r=needed[name];buf=ar.extractfile(ent).read();h=r["blob"]
                assert hashlib.sha1(b"blob "+str(len(buf)).encode()+b"\0"+buf).hexdigest()==h
                dest=root/h[:2]/h;dest.parent.mkdir(exist_ok=True);dest.write_bytes(buf)
    assert all((root/r["blob"][:2]/r["blob"]).is_file() for r in new)
    save(RES/"us_download.json",{"counts":{s:sum(r["site"]==s for r in new) for s in dates},"old_raw_overlap":len({r["blob"] for r in new}&used)})
if __name__=="__main__":main()
