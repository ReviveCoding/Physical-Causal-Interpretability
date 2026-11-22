from pathlib import Path
import os,sys,json,hashlib
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
V3=Path(os.environ.get('PCI_V3',ROOT.parent/'physical_causal_v3'))
sys.path.insert(0,str(V3/'src'))
from pci3_io import BASE,V2
RES=ROOT/'results'
DATA=ROOT/'data'
RES.mkdir(exist_ok=True); DATA.mkdir(exist_ok=True)
PANELS=('T1','T2','T3','T4','continuous','law_shift')
def sha(s): return hashlib.sha256(str(s).encode()).hexdigest()
def save_json(path,value):
    tmp=path.with_suffix('.writing')
    def cast(v):
        if isinstance(v,np.ndarray):return v.tolist()
        if isinstance(v,np.generic):return v.item()
        raise TypeError(str(type(v)))
    tmp.write_text(json.dumps(value,indent=2,default=cast,ensure_ascii=False)+'\n');tmp.replace(path)
def save_npz(path,**kwargs):
    tmp=path.with_suffix('.tmp.npz');np.savez_compressed(tmp,**kwargs);tmp.replace(path)
def cluster_interval(vals,groups=None,n=3000):
    val=np.asarray(vals,float)
    if not len(val):return [None,None]
    if groups is None:groups=np.arange(len(val))
    _,ix=np.unique(groups,return_inverse=True);s=np.bincount(ix,weights=val);counts=np.bincount(ix)
    rng=np.random.default_rng(44031);out=[]
    for i in range(0,n,100):
        take=rng.integers(len(s),size=(min(100,n-i),len(s)))
        out.extend(s[take].sum(1)/counts[take].sum(1))
    return np.quantile(out,[.025,.975]).tolist()
def fresh_role(role):return 'pci4_'+role
