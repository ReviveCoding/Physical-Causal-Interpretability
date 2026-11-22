import concurrent.futures,os,subprocess,sys
from pathlib import Path
from pci3_io import RES
from physics_core import compile_kernel
def run(job):
    role,p,n=job
    with (RES/f"log_physics_{role}_{p}.txt").open("w") as f:
        subprocess.run([sys.executable,str(Path(__file__).with_name("physics_run.py")),role,p,str(n)],check=True,stdout=f,stderr=subprocess.STDOUT)
if __name__=="__main__":
    compile_kernel()
    jobs=[(r,p,96) for r in ["cal","risk"] for p in ["T1","T4","continuous","law_shift"]]
    jobs += [("test",p,192) for p in ["T1","T2","T3","T4","continuous","law_shift"]]
    jobs += [("test","identity",64),("test","nuisance",64),("test","witness",2)]
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:list(ex.map(run,jobs))
