"""Offline verification and refitting of the released experiment matrices."""
import argparse
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import zipfile

ROOT=Path(__file__).resolve().parent


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def main():
    arg=argparse.ArgumentParser()
    arg.add_argument("mode",choices=("verify","refit","raw-us","raw-uk"))
    arg.add_argument("--output",type=Path)
    arg.add_argument("--uk-source",type=Path)
    a=arg.parse_args()
    manifest=ROOT/"SHA256SUMS"
    for line in manifest.read_text().splitlines():
        expected,name=line.split("  ",1)
        if digest(ROOT/name)!=expected:raise ValueError(f"Integrity check failed for {name}")
    dependency=ROOT/"dependencies/Physical_Causal_Followup_Reproduction.zip"
    unpacked=ROOT/".dependencies"
    v2=unpacked/"Physical_Causal_Followup_v2"
    with zipfile.ZipFile(dependency) as z:
        z.extractall(unpacked)
    env={**os.environ,"PCI_V2":str(v2),"PCI_ORIGINAL":str(v2/"original"),"OMP_NUM_THREADS":"1",
         "OPENBLAS_NUM_THREADS":"1","MKL_NUM_THREADS":"1","MALLOC_ARENA_MAX":"1"}
    out=ROOT/"results"
    if a.mode=="refit":
        out=a.output.resolve() if a.output else ROOT/"refit-results"
        if out.resolve()==(ROOT/"results").resolve():raise ValueError("Choose a new output directory for refitting.")
    elif a.output:arg.error("--output is used for refit")
    env["PCI_V3_RESULTS"]=str(out)
    def run(file,*args):
        subprocess.run([sys.executable,str(file),*map(str,args)],env=env,check=True)
    def task(file,*args):
        run(ROOT/"src"/(file+".py"),*args)
    if a.mode=="verify":
        task("verify")
    elif a.mode=="raw-us":
        env["PCI_V3_DATA"]=str(ROOT/"rebuilt-us/data")
        env["PCI_V3_RESULTS"]=str(ROOT/"rebuilt-us/results")
        run(v2/"src/fetch_acn.py")
        link=v2/"data/field_raw"
        if not link.exists():link.symlink_to("acn_raw",target_is_directory=True)
        task("acn_get");task("us_prepare")
        import numpy as np
        for site in ("caltech","jpl","office_01"):
            with np.load(ROOT/f"rebuilt-us/data/{site}.npz") as new,np.load(ROOT/f"data/{site}.npz") as old:
                for k in old.files:np.testing.assert_array_equal(new[k],old[k])
    elif a.mode=="raw-uk":
        if not a.uk_source:arg.error("--uk-source must point to the original CrowdCharge ZIP")
        # Keep the archived byte-identical transport matrix separate. NPZ compression
        # varies by platform, while the arrays are the scientific equivalence criterion.
        task("uk_get",a.uk_source,v2/"src",ROOT/"uk_rebuilt.npz")
        import numpy as np
        with np.load(ROOT/"uk_rebuilt.npz") as new,np.load(ROOT/"data/uk_v3.npz") as old:
            for k in old.files:np.testing.assert_array_equal(new[k],old[k])
    else:
        for part in ("uk","us","lag"):task("field",part)
        task("physics_batch");task("summary","physics")
        task("readout");task("readout_ablation")
        for seed in (17,43,97):task("labels",seed)
        task("summary","acquisition")
        task("diagnostics","field");task("diagnostics","labels")
        task("cost_replay");task("verify")


if __name__=="__main__":
    main()
