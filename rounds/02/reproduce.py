"""Verify the delivered evidence or independently refit it in a new results directory."""
import argparse,os,subprocess,sys
from pathlib import Path
root=Path(__file__).resolve().parent
def run(file,*arguments):
    subprocess.run([sys.executable,str(root/'src'/file),*arguments],check=True,cwd=root,env=os.environ.copy())
def main():
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=['verify','refit'])
    p.add_argument('--out',default='independent_results');args=p.parse_args()
    for k in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','MALLOC_ARENA_MAX']:os.environ[k]='1'
    if args.mode=='verify':
        run('verify_results.py');run('verify_refit.py');return
    target=Path(args.out).resolve()
    if target.exists() and any(target.iterdir()):raise SystemExit('Choose an empty results directory for an independent refit.')
    os.environ['PCI_FOLLOWUP_RESULTS']=str(target)
    for task in [('field_models.py',),('field_external.py','freeze'),('field_external.py','score'),('field_extra.py',),('mechanism.py',),('hybrid.py',),('label_selection.py',),('summarize.py','mech','acq'),('audit_slices.py',),('sensitivity.py',),('verify_results.py',),('verify_refit.py',)]:run(*task)
if __name__=='__main__':main()
