from data6 import *
import urllib.request as ur,zipfile,concurrent.futures,shutil
url='https://connecteddata.nationalgrid.co.uk/dataset/a33247f4-e48e-49f1-ae4e-75e8448bb31c/resource/ea92a8c2-b23a-4108-9340-384dee27aba8/download/crowd-charge-meter-values.zip'
length=188915502;dest=BASE/'pc6_design_work'/'field_raw';dest.mkdir(exist_ok=True)
def fetch():
 assert (ROOT/'freeze.json').exists()
 target=dest/'UK.zip';expected='ed001d0dfe9cf59540a11f7da45e5500c7981a9acfccb2c0e6b4aae0ee4a4f42'
 if target.exists() and sha(target)==expected:return target
 try:
  with ur.urlopen(ur.Request(url,headers={'User-Agent':'Mozilla/5.0'}),timeout=35) as r,target.open('wb') as f:shutil.copyfileobj(r,f)
  if sha(target)==expected:return target
 except Exception as e:print(type(e).__name__,flush=True)
 def chunk(x):
  a=x*2**22;b=min(length,a+2**22)-1
  for attempt in range(3):
   try:
    with ur.urlopen(ur.Request(url+'?range='+str(a),headers={'Range':f'bytes={a}-{b}','User-Agent':'Mozilla/5.0'}),timeout=25) as f:
     assert f.headers.get('Content-Range','').startswith(f'bytes {a}-{b}/');buf=f.read();assert len(buf)==b+1-a
    p=dest/f'part{x}';p.write_bytes(buf);return p
   except Exception as err:failure=err
  raise failure
 with concurrent.futures.ThreadPoolExecutor(5) as ex:chunks=list(ex.map(chunk,range((length+2**22-1)//2**22)))
 with target.open('wb') as f:
  for p in chunks:f.write(p.read_bytes())
 assert sha(target)==expected
 return target
if __name__=='__main__':print(fetch(),flush=True)

