import json, os, sys, hashlib
from pathlib import Path
HOME = Path(__file__).resolve().parents[1]
candidates = [HOME/'original', HOME.parent/'design_sources/four_project_root/branches/physical_causal/execution', HOME.parent/'branches/physical_causal/execution']
BASE = Path(os.environ['PCI_ORIGINAL']) if 'PCI_ORIGINAL' in os.environ else next((p for p in candidates if (p/'src/data.py').is_file()), candidates[0])
sys.path.insert(0,str(BASE/'src'))
RES = Path(os.environ.get('PCI_FOLLOWUP_RESULTS', HOME/'results')).resolve()
DATA = HOME/'data'
RES.mkdir(parents=True,exist_ok=True); DATA.mkdir(exist_ok=True)
def save(name,x):
    path=RES/name
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(x,indent=2,ensure_ascii=False,allow_nan=False,default=lambda v:v.item()))
    tmp.replace(path)
def hashed(x):return hashlib.sha256(str(x).encode()).hexdigest()
