"""Restore the pinned public inputs for an optional rerun from the original source files."""
import concurrent.futures
import hashlib
import os
import shutil
import sys
import time
import urllib.request
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
RAW=ROOT/'data/raw'
KIT='https://zenodo.org/records/17866847/files/'
SOURCES={
 'uk.zip':('https://connecteddata.nationalgrid.co.uk/dataset/a33247f4-e48e-49f1-ae4e-75e8448bb31c/resource/ea92a8c2-b23a-4108-9340-384dee27aba8/download/crowd-charge-meter-values.zip','sha256','ed001d0dfe9cf59540a11f7da45e5500c7981a9acfccb2c0e6b4aae0ee4a4f42'),
 'us.tar.gz':('https://codeload.github.com/tongxin-li/ACN-Data-Static/tar.gz/abb7cf15cc7108913e965d4375cc7270d532b65f','sha256','003f4f0732ab9fa85945a5182294257cc7da0aef2b16985e62d9b6ff627d7129'),
 'charging.csv':(KIT+'charging.csv?download=1','md5','d31d686929a10ed78f5b74fcf036c504'),
 'ev-charging_lf.parquet':(KIT+'ev-charging_lf.parquet?download=1','md5','0327dae2664c79ecde0bd07166bf6b1d')}
def digest(path,mode):
    with path.open('rb') as f:return hashlib.file_digest(f,mode).hexdigest()
def chunked(url,path,size):
    block=8*1024*1024
    cache=RAW/'kit_ranges';cache.mkdir(exist_ok=True)
    def fetch(start):
        stop=min(size,start+block)-1;part=cache/str(start)
        if part.exists() and part.stat().st_size==stop-start+1:return part
        for i in range(4):
            try:
                rq=urllib.request.Request(url+'&range='+str(start),headers={'Range':f'bytes={start}-{stop}'})
                with urllib.request.urlopen(rq,timeout=80) as resp:
                    if resp.status!=206 or resp.headers.get('Content-Range')!=f'bytes {start}-{stop}/{size}':raise ValueError('invalid HTTP range')
                    with part.open('wb') as out:shutil.copyfileobj(resp,out)
                if part.stat().st_size!=stop-start+1:raise IOError('incomplete range')
                return part
            except Exception:
                if i==3:raise
                time.sleep(2**i)
    with concurrent.futures.ThreadPoolExecutor(5) as ex:
        with path.open('wb') as out:
            for part in ex.map(fetch,range(0,size,block)):
                with part.open('rb') as src:shutil.copyfileobj(src,out)
def main(names):
    RAW.mkdir(exist_ok=True,parents=True)
    for name in names:
        url,alg,expected=SOURCES[name]
        assert expected
        dest=RAW/name
        if dest.exists() and digest(dest,alg)==expected:continue
        tmp=RAW/(name+'.download')
        if name.endswith('parquet'):chunked(url,tmp,422470722)
        else:
            with urllib.request.urlopen(url,timeout=240) as src,tmp.open('wb') as out:shutil.copyfileobj(src,out)
        if digest(tmp,alg)!=expected:raise ValueError(f'{name} checksum mismatch')
        os.replace(tmp,dest)
if __name__=='__main__':main(sys.argv[1:] or SOURCES.keys())
