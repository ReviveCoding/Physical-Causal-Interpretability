"""Verify the released evidence or rerun the frozen experiment in a new directory."""
import argparse,hashlib,os,pathlib,shutil,subprocess,sys,zipfile
from io import BytesIO
P=pathlib.Path(__file__).resolve().parent
def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def verify():
    lines=(P/'SHA256SUMS').read_text().splitlines()
    for line in lines:
        h,name=line.split('  ',1);p=P/name
        if not p.is_file() or digest(p)!=h:raise RuntimeError('SHA-256 mismatch: '+name)
    print('Verified',len(lines),'files')
def unpack_old(w):
    root=w/'r5_external';root.mkdir()
    def nested(z,suffix):return zipfile.ZipFile(BytesIO(z.read(next(n for n in z.namelist() if n.endswith(suffix)))))
    def write(z,folder):
        for n in z.namelist():
            if n.endswith('.zip') or n.endswith('/'):continue
            if pathlib.Path(n).is_absolute() or '..' in pathlib.Path(n).parts:raise ValueError(n)
            z.extract(n,root/folder)
    with zipfile.ZipFile(P/'history/Physical_Causal_All_Results_Through_Round4.zip') as four:
        write(four,'r4')
        with nested(four,'Physical_Causal_All_Results_and_Analysis_v3.zip') as v3:
            write(v3,'rv3')
            with nested(v3,'Third_Experiments_Reproduction.zip') as three:write(three,'r3')
            with nested(v3,'Physical_Causal_Complete_Results_20261121.zip') as union:
                write(union,'old')
                with nested(union,'Experiment_Reproduction.zip') as one:write(one,'r1')
                with nested(union,'Followup_Reproduction.zip') as two:write(two,'r2')
def run(args):
    verify()
    work=pathlib.Path(args.output_dir).absolute();work.mkdir(parents=True,exist_ok=False)
    orig=P/'confirmed';root=work/'Physical_Causal_R5_Canonical'
    for folder in ('src','config','data'):shutil.copytree(orig/folder,root/folder)
    for name in ('models','results','logs'):(root/name).mkdir()
    unpack_old(work);env={**os.environ,'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1'}
    def execute(script,*argv):subprocess.run([sys.executable,str(root/'src'/script),*argv],env=env,check=True,cwd=work)
    for source,target in [('fast.cpp','fast.so'),('physics_general.cpp','physics_general.so')]:
        subprocess.run(['g++','-std=c++17','-O3','-shared','-fPIC',str(root/'src'/source),'-o',str(root/'src'/target)],check=True)
    for name in ('lineage.json','acn_inventory.json','acn_acquisition.json'):shutil.copy2(orig/'results'/name,root/'results'/name)
    if args.mode=='retrain':
        execute('train5.py');execute('inverse5.py','fit');execute('anchors5.py','fit');execute('score5.py','cal')
    else:
        shutil.copytree(orig/'models',root/'models',dirs_exist_ok=True)
        for name in ('training.json','time_caps.json','model_freeze.json','calibrators.json'):shutil.copy2(orig/'results'/name,root/'results'/name)
        (root/'results/predictions').mkdir(exist_ok=True)
    execute('freeze5.py');execute('run_core.py');execute('field5.py');execute('blind_witness.py');execute('details5.py');execute('audit_results.py');execute('lineage_extra.py');execute('extra_controls5.py');execute('field_slice_note.py')
    print('Recomputed decision ledger:',root/'results/decisions.json')
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('mode',choices=['verify','rescore','retrain'],default='verify',nargs='?');a.add_argument('--output-dir',default=None);args=a.parse_args()
    if args.mode=='verify':verify()
    elif not args.output_dir:a.error('--output-dir must name a new directory')
    else:run(args)
