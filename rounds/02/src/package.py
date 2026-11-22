from pathlib import Path
import hashlib,zipfile
from followup_io import HOME,RES,DATA,BASE
root='Physical_Causal_Followup_v2/'
def main():
    payload={}
    def add(p,name=None):
        p=Path(p);n=str(name or p.relative_to(HOME));assert n not in payload and p.is_file()
        payload[n]=p
    for n in ['protocol.json','protocol.sha256','field_addendum.txt','field_addendum.sha256','hybrid_addendum.txt','hybrid_addendum.sha256','requirements.txt','REPRODUCE.md','reproduce.py']:add(HOME/n)
    add(HOME/'delivery/Physical_Causal_Followup_Experiments_KO.md','Physical_Causal_Followup_Experiments_KO.md')
    for p in sorted((HOME/'src').glob('*.py')):add(p)
    for p in sorted(RES.iterdir()):
        if p.suffix in ['.npz','.json','.csv','.gz','.joblib']:add(p)
    for site in ['caltech','jpl','office_01','crowdcharge']:
        for suffix in ['.npz','_sessions.json']:add(DATA/(site+suffix))
    add(DATA/'crowdcharge_derived.npz')
    for name in ['src/models.py','src/data.py','src/field_ingest.py','input/field_inventory.json','evidence/field_download.json','evidence/field_split.json','evidence/split_all.json','evidence/gru_receipt.json','evidence/imputation.json',*[f'input/field_final_{s}.npz' for s in ['caltech','jpl','office_01']],*[f'models/main_{s}.pkl' for s in [17,43,97]],'vendor/TwinResolve/experiments/interventions/TwinResolve/src/physical.py','vendor/TwinResolve/experiments/interventions/TwinResolve/src/setup_kernel.py']:
        add(BASE/name,'original/'+name)
    for path in (BASE/'vendor/TwinResolve/experiments/transfer/TwinResolve_Research_Transfer/src').rglob('*'):
        if path.is_file() and (path.suffix=='.py' or path.name=='LICENSE') and '__pycache__' not in path.parts:
            add(path,'original/'+str(path.relative_to(BASE)))
    target=HOME/'delivery/Physical_Causal_Followup_Reproduction.zip';tmp=target.with_suffix('.zip.partial')
    with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=5) as z:
        idx=[]
        for n,p in sorted(payload.items()):
            h=hashlib.file_digest(p.open('rb'),'sha256').hexdigest();idx.append(h+'  '+n)
            z.write(p,root+n)
        z.writestr(root+'SHA256SUMS','\n'.join(idx)+'\n')
    tmp.replace(target)
    print(len(payload),target.stat().st_size,hashlib.file_digest(target.open('rb'),'sha256').hexdigest())
if __name__=='__main__':main()
