"""Offline integrity/metric verification and independent CPU refits in a new directory."""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parent
HIST='Physical_Causal_All_Results_and_Analysis_v3.zip'
OLD_SHA='03bc4be3814e91d7106bd6b3726a9ffcc599c77b108a19f7f62a5d037be8fa8a'
def checksum(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def manifest():
    p=ROOT/'SHA256SUMS'
    for line in p.read_text().splitlines():
        expected,rel=line.split('  ',1)
        if checksum(ROOT/rel)!=expected:raise ValueError('checksum '+rel)
def extract_member(z,name,out):
    with z.open(name) as a,out.open('wb') as b:shutil.copyfileobj(a,b)
def dependencies():
    hist=ROOT/'history'/HIST
    if checksum(hist)!=OLD_SHA:raise ValueError('history checksum')
    dest=ROOT/'_dependencies';dest.mkdir(exist_ok=True)
    v3=dest/'Physical_Causal_Third_Experiments';v2=dest/'Physical_Causal_Followup_v2'
    if not (dest/'ready').is_file():
        with zipfile.ZipFile(hist) as z:
            extract_member(z,'round_3/Physical_Causal_Third_Experiments_Reproduction.zip',dest/'v3.zip')
            extract_member(z,'history/Physical_Causal_Complete_Results_20261121.zip',dest/'cumulative.zip')
        with zipfile.ZipFile(dest/'v3.zip') as z:z.extractall(dest)
        with zipfile.ZipFile(v3/'dependencies/Physical_Causal_Followup_Reproduction.zip') as z:z.extractall(dest)
        with zipfile.ZipFile(dest/'cumulative.zip') as z:extract_member(z,'source_index/acn_public_file_index.json',v2/'data/records.json')
        (dest/'ready').write_text(OLD_SHA+'\n')
    return dict(PCI_V3=str(v3),PCI_V2=str(v2),PCI_ORIGINAL=str(v2/'original'))
def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('operation',choices=['verify','refit','raw'])
    ap.add_argument('--output',type=Path);a=ap.parse_args()
    manifest();dep=dependencies();target=ROOT
    if a.operation!='verify':
        if a.output is None:ap.error('--output must name a new directory for refit and raw')
        target=a.output.resolve()
        if target==ROOT or ROOT in target.parents or target.exists():ap.error('choose a new directory outside the archive')
        target.mkdir(parents=True);shutil.copytree(ROOT/'src',target/'src',ignore=shutil.ignore_patterns('__pycache__'))
        (target/'results').mkdir();(target/'data').mkdir()
        for p in ROOT.glob('protocol*'):shutil.copyfile(p,target/p.name)
        if a.operation=='refit':
            for p in (ROOT/'data').iterdir():
                if p.is_file():shutil.copyfile(p,target/'data'/p.name)
            for fn in ['uk_ingestion.json','uk_clocks_extra.json','us_ingestion.json','uk_allocation_summary.json','uk_allocation_events.csv.gz']:
                shutil.copyfile(ROOT/'results'/fn,target/'results'/fn)
    temp=target/'_tmp';temp.mkdir(exist_ok=True)
    env={**os.environ,**dep,'TMPDIR':str(temp),'OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','PYTHONDONTWRITEBYTECODE':'1'}
    def run(script,*args):
        subprocess.run([sys.executable,str(target/'src'/script),*args],cwd=target,env=env,check=True)
    if a.operation=='verify':run('verify4.py');return
    if a.operation=='raw':
        run('fetch_public.py')
        run('uk_prepare.py');run('uk_prepare.py','--extra');run('us_prepare4.py');run('public_signals.py');run('kit4.py','--raw')
        import numpy as np
        import pandas as pd
        for p in (ROOT/'data').glob('*.npz'):
            with np.load(p) as x,np.load(target/'data'/p.name) as y:
                assert set(x.files)==set(y.files)
                for k in x.files:
                    if x[k].dtype.kind in 'if':np.testing.assert_allclose(x[k],y[k],atol=1e-6,equal_nan=True)
                    else:np.testing.assert_array_equal(x[k],y[k])
        for name in ('kit_seconds.csv.gz','kit_recordings.csv'):
            pd.testing.assert_frame_equal(pd.read_csv(ROOT/'data'/name),pd.read_csv(target/'data'/name),rtol=1e-6,atol=1e-6)
        for name in ('uk_allocation_events.csv.gz','kit_step_events.csv.gz','kit_prior_current.csv.gz'):
            base=pd.read_csv(ROOT/'results'/name);cols=['recording','utc'] if 'recording' in base else ['session','utc']
            actual=pd.read_csv(target/'results'/name)
            pd.testing.assert_frame_equal(base.sort_values(cols).reset_index(drop=True),actual.sort_values(cols).reset_index(drop=True),rtol=1e-6,atol=1e-6)
        for name in ('us_sources.json','us_counts.json'):
            assert json.loads((ROOT/'data'/name).read_text())==json.loads((target/'data'/name).read_text())
        return
    for clk in ['arrival','scheduled','scheduled30','delay120','us']:run('field4.py',clk)
    for script in ['physical4.py','physical_stats.py','timing4.py','range4.py','representation4.py']:run(script)
    for seed in ['17','43']:run('label4.py',seed);run('label_cost4.py',seed)
    for script in ['kit4.py','kit_benchmark.py','comparisons4.py','uncertainty4.py','verify4.py']:run(script)
if __name__=='__main__':main()
