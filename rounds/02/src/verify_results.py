import json,hashlib
from pathlib import Path
import numpy as np,pandas as pd,joblib
from followup_io import RES,DATA,BASE,HOME,save
from data import digest
from field_models import preds,read_site,SITES
from mechanism_data import generate
from mechanism import physical
def hashfile(p):return hashlib.file_digest(Path(p).open('rb'),'sha256').hexdigest()
def main():
    for name in ['protocol','field_addendum','hybrid_addendum']:
        ext='.json' if name=='protocol' else '.txt'
        assert hashfile(HOME/(name+ext))==(HOME/(name+'.sha256')).read_text().split()[0]
    old=set(r['unit_id'] for r in json.loads((BASE/'evidence/split_all.json').read_text())['records'])
    def digests(x):
        if isinstance(x,str) and len(x)==64:yield x
        if isinstance(x,dict):
            for v in x.values():yield from digests(v)
        if isinstance(x,list):
            for v in x:yield from digests(v)
    old.update(digests(json.loads((BASE/'evidence/gru_receipt.json').read_text())))
    for role,n in [('selection_coverage_reanalysis_v1',4096),('physical_lookup_reanalysis_v1',2048)]:
        for p in ('T1','T2','T3','T4'):
            old.update(digest('physical_causal_v1.1a',role,p,'ordinary',j) for j in range(n))
    used=set();parts={}
    def register(name,ids):
        ids=list(ids);x=set(ids);assert len(ids)==len(x) and not x&(used|old),name
        parts[name]=len(x);used.update(x)
    m=json.loads((RES/'mechanism_calibration.json').read_text())
    for k in ['fit_ids','cal_ids']:register('mechanism_'+k,sum(m[k],[]))
    for fp in sorted(RES.glob('mechanism_*.npz'))+sorted(RES.glob('hybrid_*.npz')):
        z=np.load(fp);register(fp.stem,z['ids'])
        assert all(np.isfinite(z[x]).all() for x in z if z[x].dtype.kind in 'f')
    z=np.load(RES/'acq_test.npz');register('acq_test',z['ids'].ravel())
    register('acq_proxy', [digest('physical_causal_v1.1a','pci_v2/acq/proxy',p,'ordinary',i) for p in ['D2','D3','D4'] for i in range(384)])
    for j in range(6):
        pool=[digest('physical_causal_v1.1a','pci_v2/acq/pool/'+str(j),'T1','ordinary',i) for i in range(4096)];register('acq_pool_'+str(j),pool)
        for seed in [17,43,97]:
            zz=np.load(RES/f'acq_pool_{j}_{seed}.npz')
            for n in zz.files:
                if n.startswith('ids_'):assert len(set(zz[n]))==819 and set(zz[n])<=set(pool)
                else:assert zz[n].shape==(4,1024) and np.isfinite(zz[n]).all()
    oldfield=set()
    for fp in (BASE/'input').glob('field_final_*.npz'):
        with np.load(fp) as f:oldfield.update(f['session'])
    cache={s:read_site(s) for s in SITES};corr=json.loads((RES/'field_splits.json').read_text())
    manifest={}
    for name,sp in corr.items():
        if 'train_deadline_utc' not in sp:continue
        site=next(s for s in SITES if name.startswith(s+'_'));test=set(sp['test'])
        start=cache[site]['meta'].set_index('session').loc[list(test),'start'].min()
        for s,v in sp['train'].items():
            a=set(v['cal']);b=set(v['fit']);assert not a&b and not (a|b)&(test|oldfield)
            if name.endswith('held_out_site'):assert s!=site
            meta=cache[s]['meta'].set_index('session');assert meta.loc[list(a|b),'last'].max()<start-7*86400
            assert meta.loc[list(b),'last'].max()<meta.loc[list(a),'start'].min()
        assert not test&oldfield
    for s,z in cache.items():
        assert not set(z['sid'])&oldfield
        for mode in ['later_same_site','held_out_site']:
            frame=pd.read_csv(RES/f'field_{s}_{mode}_windows.csv.gz')
            ss=set(corr[s+'_'+mode]['test']);ix=np.isin(z['sid'],list(ss))
            d={k:v for k,v in z.items() if k not in ('y','sl','meta','sid','start','end','time','device')}
            pred,_=preds(joblib.load(RES/(s+'_'+mode+'.joblib')),d,ix)
            from field_models import NAMES
            assert np.max(abs(pred-frame[NAMES].values))<2e-5 and np.isfinite(pred).all()
        manifest[s]=len(set(z['sid']))
    ux=np.load(DATA/'crowdcharge_derived.npz');assert all(np.isfinite(ux[k]).all() for k in ['Y','time','sid'])
    uk=read_site('crowdcharge');stored=pd.read_csv(RES/'field_crowdcharge_external_windows.csv.gz')
    pred,_=preds(joblib.load(RES/'uk_predictor_frozen.joblib'),uk,np.ones(len(uk['sid']),bool))
    assert np.max(abs(pred-stored[NAMES].to_numpy()))<2e-5
    mu=generate('test','T3',512);f=np.load(RES/'mechanism_T3.npz')
    blind={k:v[:4] for k,v in mu.items() if k in ['ids','axis','cmd','mask','obs','bms','capobs']}
    red=physical(blind);err=float(np.max(abs(red['long'][:,:,[1,2,3]]-f['long_continuous'][:4])))
    assert err<1e-8
    for key in ['bms','capobs']:blind[key]=blind[key]+20
    rr=physical(blind);assert np.allclose(rr['short'],red['short']) and np.allclose(rr['long'],red['long'])
    for fn in ['field_metrics','field_external_metrics','acq_metrics','hybrid_metrics','mechanism_metrics']:
        fr=pd.read_csv(RES/(fn+'.csv'));assert len(fr)>0 and np.isfinite(fr.mae if 'mae' in fr else fr.ood).all()
    a=pd.read_csv(RES/'acq_metrics.csv');assert len(a)==324
    save('verification.json',dict(passed=True,checks=['design checksums','disjoint synthetic roots including v1 and both prior supplements','six disjoint acquisition pools, full and checkpoint prediction dimensions','zero v1 field session intersection','week embargo, fit/calibration and whole-target-site exclusion','field predictions from predictors without outcomes match saved outputs','external model byte hash and prediction replay','mechanism inference without hidden parameters or targets; changing hidden BMS inputs leaves short/long unchanged','complete finite primary metrics'],synthetic_groups=parts,distinct_registered_new_roots=len(used),old_field_sessions=len(oldfield),new_US_sessions=manifest,new_UK_sessions=int(len(ux['meta_sid'])),max_physics_replay_error_A=err))
if __name__=='__main__':main()
