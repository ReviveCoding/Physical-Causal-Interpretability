import json
import numpy as np,joblib,pandas as pd
from followup_io import BASE,RES,save
from field_models import read_site,SITES,fit_sources,preds,NAMES
from data import setup,realize,take
from models import repair
from label_selection import test
def main():
    rows=json.loads((RES/'field_splits.json').read_text())['jpl_held_out_site']
    cache={s:read_site(s) for s in SITES};z=cache['jpl']
    before=pd.Timestamp(rows['train_deadline_utc']).timestamp()
    model,split=fit_sources(cache,[s for s in SITES if s!='jpl'],before);assert split==rows['train']
    ix=np.isin(z['sid'],rows['test']);a,_=preds(model,z,ix)
    raw=pd.read_csv(RES/'field_jpl_held_out_site_windows.csv.gz')[NAMES].to_numpy()
    field_err=float(abs(a-raw).max());assert field_err<2e-5
    b=joblib.load(BASE/'models/main_17.pkl')
    d=setup('pci_v2/acq/pool/0','T1',4096);lookup={x:i for i,x in enumerate(d['ids'])}
    panels={p:realize(setup('pci_v2/acq/final',p,1024),True) for p in ['T1','T2','T3','T4']}
    f=np.load(RES/'acq_pool_0_17.npz');errors={}
    for arm in ['random','strat_gain_internal']:
        ids=np.array([lookup[i] for i in f['ids_'+arm]])
        model,trace,_=repair(b['model'],realize(take(d,ids)),b['U'],17,'R_PAIRED_ALL')
        assert len(trace)==8 and trace[-1][0]==200
        errors[arm]=float(np.max(abs(test(model,panels)-f[arm])))
        assert errors[arm]<1e-5
    save('refit_checks.json',{'independent_field_fit_max_A':field_err,'acquisition_full_refit_max_A':errors,'seed':17,'pool':0})
if __name__=='__main__':main()
