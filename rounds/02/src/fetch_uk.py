import urllib.request as u, shutil,hashlib,zipfile,re,concurrent.futures
from followup_io import DATA,save
url='https://connecteddata.nationalgrid.co.uk/dataset/a33247f4-e48e-49f1-ae4e-75e8448bb31c/resource/ea92a8c2-b23a-4108-9340-384dee27aba8/download/crowd-charge-meter-values.zip'
def download(source):
    temp=DATA/'crowd.zip.part'
    with u.urlopen(source,timeout=110) as f,temp.open('wb') as out:
        if f.read(2)!=b'PK': raise ValueError('not a ZIP')
        out.write(b'PK');shutil.copyfileobj(f,out,1024*1024)
    with zipfile.ZipFile(temp) as arc:print([(v.filename,v.file_size) for v in arc.infolist()][:8],flush=True)
    temp.replace(DATA/'crowd.zip')
    save('uk_source.json',{'source':source,'sha256':hashlib.file_digest((DATA/'crowd.zip').open('rb'),'sha256').hexdigest()})
if __name__=='__main__':
    try:download(url)
    except Exception as e:print(repr(e),flush=True);raise
