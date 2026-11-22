import argparse,datetime as dt,json,sys,time,joblib,copy
from pathlib import Path
import numpy as np,torch
from data import *
from models import *
from evaluation import diagnose,correction
from analysis import aggregate,decisions
sys.path.insert(0,str(ROOT.parents[2]))
from rootkit.provenance import object_hash
from rootkit.contracts import validate_splits

def now():return dt.datetime.now(dt.timezone.utc).isoformat()
def jread(name):return json.loads((OUT/name).read_text())
def build_split(plan,field=False):
    records=[]
    def add(h,part,sub):records.append(dict(unit_id=h,partition=part,evaluation_partition=sub,leakage_keys=['root:'+h],parent_ids=[]))
    for name,n,part,alias in [('initial',3072,'train','train_base'),('loss',4096,'train','train_base'),('discover',2048,'discovery','train_discovery'),('pool',4096,'discovery','train_discovery'),('dev',512,'dev','dev_selection'),('cal',512,'calibration','calibration')]:
        for i in range(n):add(digest('physical_causal_v1.1a','main/'+name,'T1','ordinary',i),part,alias)
    for job,n in [('diagnostic_test',plan['diagnostic_N']),('repair_test',plan['repair_N'])]:
        for panel in ('T1','T2','T3','T4'):
            for k,N in ([('ordinary',n),('identity',(n+7)//8),('low',(n+7)//8)] if job=='diagnostic_test' else [('ordinary',n)]):
                for i in range(N):add(digest('physical_causal_v1.1a',job,panel,k,i),'final',job)
    if field:
        for f in sorted(DATA.glob('field_final_*.npz')):
            with np.load(f) as z:
                for h in np.unique(z['session']):add(str(h),'final','repair_test')
    doc=dict(schema_version='1.0',project_id='physical_causal',split_id='physical_causal_1.1a_'+('all' if field else 'simulation'),status='locked',records=records)
    assert not validate_splits(doc,ready=True),validate_splits(doc,ready=True)[:4]
    path=OUT/('split_'+('all' if field else 'simulation')+'.json')
    write_json(path,doc)
    return sha(path)
def lock(mode,plan,withfield=False):
    rec=OUT/(mode+'_receipt.json')
    if rec.exists():return jread(rec.name)
    part='diagnostic_test' if mode=='diagnosis' else 'repair_test'
    ids=build_split(plan,withfield)
    paths=list(sorted((ROOT/'src').glob('*.py')))+list(sorted((ROOT/'models').glob('main_*.pkl')))+[ROOT.parent/'configs/Physical_Causal_Preregistration_v1.1.json',OUT/'amendment.json',OUT/'planning.json']
    if mode=='repair':paths+=list(sorted((ROOT/'models').glob('cost_*.pt')))+list(sorted(OUT.glob('cost_*.json')))+[OUT/'field_split.json']
    hs={str(p.relative_to(ROOT.parent)):sha(p) for p in paths}
    doc=dict(schema_version='1.0',project_id='physical_causal',plan_id=part+'_1.1a',status='frozen',estimand='specified in 1.1a and the attached original registration',primary_metric='CF effect MAE and inactive false effect' if mode=='diagnosis' else 'OOD forecast MAE and ID noninferiority',secondary_metrics=['cost','physical consistency','coverage','selectivity','triage'],eligibility_rule='registered causal cell, source lineage, or verified field cutoff and coverage',baseline_and_treatment='see registered arms and comparison masks',budget_basis='same 200 updates and 64 roots/batch, with separate elapsed-time study',seeds=list(SEEDS),stopping_rule='one fixed scoring pass on registered independent roots',minimum_effect_or_noninferiority_margin='registered margins in ampere, including 0.10 A',uncertainty_method='paired root bootstrap 10000',multiplicity_family='Holm two hypotheses per allocated family alpha 0.025',power_or_precision_pilot_ref=sha(OUT/'planning.json'),split_manifest_sha256=ids,model_and_config_hashes=hs,prior_final_exposure=False,final_access_events=[],frozen_at_utc=now(),evaluation_partition=part,analysis_family=mode)
    doc['plan_sha256']=object_hash({k:v for k,v in doc.items() if k not in ('plan_sha256','final_access_events')});write_json(rec,doc);return doc
def emit_access(part,job,receipt):
    with (OUT/'access.jsonl').open('a') as f:f.write(json.dumps({'partition':part,'action':job,'time':now(),'plan_sha256':receipt['plan_sha256']})+'\n')
def field_data(site):
    z=dict(np.load(DATA/f'field_final_{site}.npz'))
    a=z['X'];N=len(a);x=np.zeros((N,1,9,3),np.float32);x[:,0,:,0]=a[:,:9]/32;x[:,0,8,2]=1
    means=jread('imputation.json')
    for t in range(8):
        v=a[:,9+t];known=z['mask'][:,t]
        prior=x[:,0,t-1,1]*32 if t else np.array([means.get(str(int(round(k))),means['global']) for k in a[:,0]])
        x[:,0,t,1]=np.where(known,v,prior)/32
    return dict(x=x,y=z['Y'][:,None],ids=z['session'],mask=z['mask'],sub=np.zeros(N,int),cmd=a[:,:9],panel=site,time=z['time'])
def main(mode):
    plan=jread('planning.json')
    if mode=='repair':
        assert (OUT/'diagnosis_decisions.json').is_file()
        assert (OUT/'field_split.json').is_file()
        assert all((OUT/f'cost_{s}.json').is_file() for s in SEEDS)
    receipt=lock(mode,plan,mode=='repair');quiet=receipt['evaluation_partition'];n=plan['diagnostic_N' if mode=='diagnosis' else 'repair_N']
    path=OUT/'predictions';path.mkdir(exist_ok=True)
    shortcut=[plan['main_shortcuts'][str(seed)]['amended'] for seed in SEEDS]
    for j in range(1,5):
        panel='T'+str(j)
        for kind,count in [('ordinary',n)]+([('identity',(n+7)//8),('low',(n+7)//8)] if mode=='diagnosis' else []):
            files=[path/f'{mode}_{panel}_{kind}_{seed}.npz' for seed in SEEDS]
            if all(f.exists() for f in files):continue
            emit_access(quiet,panel+'_'+kind,receipt);d=realize(setup(quiet,panel,count,kind))
            if mode=='diagnosis':d['_ident']=ident(d,True)
            for seed,f in zip(SEEDS,files):
                if f.exists():continue
                b=joblib.load(ROOT/'models'/f'main_{seed}.pkl')
                if mode=='repair':bind_cost(b)
                out=diagnose(d,b,kind=='ordinary') if mode=='diagnosis' else correction(d,b,True)
                np.savez_compressed(f,**out)
            print(mode,panel,kind,'scored',flush=True)
    if mode=='repair':
        for f in sorted(DATA.glob('field_final_*.npz')):
            site=f.stem.removeprefix('field_final_')
            for seed in SEEDS:
                dest=path/f'field_{site}_{seed}.npz'
                if dest.exists():continue
                emit_access(quiet,'field_'+site,receipt);d=field_data(site)
                b=joblib.load(ROOT/'models'/f'main_{seed}.pkl');bind_cost(b)
                out=correction(d,b,True);out['time']=d['time']
                out['persistence']=np.maximum(0,np.minimum(d['cmd'][:,-1],d['x'][:,0,7,1]*32))
                np.savez_compressed(dest,**out)
            print(mode,site,'scored',flush=True)
    keep={'ax','active','nonbinding','ident','cross','ref','ids','sub','swap_mixed','swap_single','wrong_mixed','randerr_single',*[n+'_mixed' for n in SIMPLE]} if mode=='diagnosis' else {'ids','sub','y',*LOSSES,*SELECT}
    inputset=[]
    for j in range(1,5):
        members=[]
        for seed in SEEDS:
            with np.load(path/f'{mode}_T{j}_ordinary_{seed}.npz') as ar:members.append({k:ar[k] for k in keep})
        inputset.append(members)
    rs=aggregate(inputset,mode,shortcut)
    vv=decisions(rs,plan['diagnostic_component_N' if mode=='diagnosis' else 'repair_component_N'])
    if mode=='diagnosis':
        orig=[plan['main_shortcuts'][str(s)]['original'] for s in SEEDS]
        if orig!=shortcut:
            original=aggregate(inputset,mode,orig)
            write_json(OUT/'diagnosis_original_H2.json',dict(components=original,decision=decisions(original,plan['diagnostic_component_N'])))
    write_json(OUT/(mode+'_decisions.json'),dict(components=rs,decisions=vv,receipt=receipt['plan_sha256'],finished_at=now()))
    print(mode,'complete',flush=True)
def bind_cost(b):
    s=b['seed'];spec=jread(f'cost_{s}.json');mods={}
    for a,v in spec['arms'].items():
        f=ROOT/'models'/f'cost_{s}_{a}.pt'
        if v['step'] and v['within_cap'] and f.exists():
            m=copy.deepcopy(b['model']);m.load_state_dict(torch.load(f,map_location='cpu',weights_only=True));mods[a]=m.eval()
        else:mods[a]=None
    b['cost_models']=mods
if __name__=='__main__':main(sys.argv[1])

