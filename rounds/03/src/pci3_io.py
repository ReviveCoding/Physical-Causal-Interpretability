import hashlib, json, os, sys
from pathlib import Path
import numpy as np

HOME=Path(__file__).resolve().parents[1]
V2=Path(os.environ.get("PCI_V2",str(HOME.parent/"physical_causal_followup_v2"))).resolve()
sys.path.insert(0,str(V2/"src"))
from followup_io import BASE
DATA=Path(os.environ.get("PCI_V3_DATA",str(HOME/"data"))).resolve()
RES=Path(os.environ.get("PCI_V3_RESULTS",str(HOME/"results"))).resolve()
DATA.mkdir(parents=True,exist_ok=True);RES.mkdir(parents=True,exist_ok=True)

def sha(x):
    return hashlib.sha256(str(x).encode()).hexdigest()

def save(path, obj):
    tmp=path.with_suffix(path.suffix+".writing")
    tmp.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False,
                   default=lambda x:x.item() if isinstance(x,np.generic) else str(x)))
    tmp.replace(path)

def ci(x, seed=565, n=4000):
    x=np.asarray(x,float)
    if len(x)<2:return (np.nan,np.nan)
    r=np.random.default_rng(seed)
    vals=np.concatenate([x[r.integers(len(x),size=(min(100,n-i),len(x)))].mean(1) for i in range(0,n,100)])
    return tuple(np.quantile(vals,[.025,.975]))
