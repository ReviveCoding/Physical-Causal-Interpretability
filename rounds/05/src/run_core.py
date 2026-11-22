import os,sys,subprocess,concurrent.futures
from pathlib import Path
from data5 import ROOT,RES
def run_one(job):
    script,role,law=job; path=ROOT/'logs'/f'{script}_{role}_{law}.log'
    with path.open('w') as f:
        p=subprocess.run([sys.executable,str(ROOT/'src'/script),role,law],stdout=f,stderr=subprocess.STDOUT)
    if p.returncode:raise RuntimeError(str(path))
    print('finished',*job,flush=True)
def main():
    assert (RES/'scoring_freeze.json').exists()
    jobs=[]
    for law in ('nom','alt'):
        for role in ('final_T1','final_T2','final_T3','final_T4','identity','one','low')+ (('internal',) if law=='nom' else ()):
            jobs.append(('score5.py',role,law))
            if role.startswith('final') or role in ('one','identity'):jobs.append(('inverse5.py',role,law))
    jobs.append(('anchors5.py','eval','nom'))
    with concurrent.futures.ThreadPoolExecutor(3) as ex:
        for _ in ex.map(run_one,jobs):pass
    run_one(('stats5.py','aggregate','nom'))
if __name__=='__main__':main()
