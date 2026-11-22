import os,time,joblib,torch,json,copy
import numpy as np
from data import *
from models import *
from fit import subset_fold
MOD=ROOT/'models'
def source(name,n,only=False):
    return realize(setup('main/'+name,'T1',n),only)
def acquisition(arm,model,seed):
    pool=source('pool',4096,True)
    ties=np.array([digest('selector_random' if arm=='S_RANDOM' else 'tie',seed,i) for i in pool['ids']])
    if arm=='S_RANDOM':scores=np.zeros(len(ties))
    elif arm=='S_ERROR':scores=np.abs(pool['y'][:,0]-basic(pool,model)[:,-1])
    else:
        d=source('discover',2048);h=encode(model,d['x'][:,0]);fold=subset_fold(d)
        ys=np.empty(len(h));features=None
        for j in range(5):
            tr=take(d,fold!=j);te=take(d,fold==j);u=alignment(model,tr,seed+100+j)
            pr=fit_probe(h[fold!=j],tr['q'][:,0]);center=h[fold!=j].mean(0)
            b,v=sel_vectors(model,te,u,center,pr);x=v if arm=='S_DIAGNOSTIC' else b
            if features is None:features=np.empty((len(h),x.shape[1]))
            features[fold==j]=x;ys[fold==j]=sel_target(model,te,u)
        if arm=='S_DIAGNOSTIC':
            u=alignment(model,d,seed);pr=fit_probe(h,d['q'][:,0]);x=sel_vectors(model,pool,u,h.mean(0),pr)[1]
        else:
            x=basic(pool,model);x=np.column_stack([x,np.abs(pool['y'][:,0]-x[:,-1]),np.eye(3)[pool['ax'][:,0]],np.eye(3)[pool['ax'][:,1]]])
        scores=make_pipeline(StandardScaler(),Ridge(alpha=2)).fit(features,ys).predict(x)
    idx=np.lexsort((ties,-scores))[:819]
    raw={key:pool[key] for key in ('ids','q','cap','cmd','noise','mask','ax','sub','panel')}
    return realize(take(raw,idx))
def run(arm,b,xx,cap=None,reserve=0):
    t=time.perf_counter();m=b['model'];seed=b['seed']
    if arm in SELECT:
        d=acquisition(arm,m,seed);name='R_PAIRED_ALL';u=b['U']
        expected=json.loads((OUT/('main_training_'+str(seed)+'.json')).read_text())['selected'][arm]
        assert d['ids'].tolist()==expected
    else:
        d=source('loss',4096);name=arm
        u=alignment(m,source('discover',2048),seed) if name=='R_MULTI_MECH' else b['U']
    pre=time.perf_counter()-t
    deadline=None if cap is None else t+cap-reserve
    fit,trace,ck=repair(m,d,u,seed,name,True,deadline)
    n=max(ck,default=0);model=None;score=0.
    if n:
        model=copy.deepcopy(m);model.load_state_dict(ck[n]);model.eval()
        t2=time.perf_counter();_ = forecast(model,xx);score=time.perf_counter()-t2
    return model,dict(step=n,preprocessing_s=pre,score_s=score,actual_total_s=time.perf_counter()-t,cap_s=cap,reservation_s=reserve,within_cap=None if cap is None else time.perf_counter()-t<=cap)
def main():
    try:os.sched_setaffinity(0,{max(os.sched_getaffinity(0))})
    except (AttributeError,OSError):pass
    plan=json.loads((OUT/'planning.json').read_text());n=plan['repair_N']
    dev=realize(setup('matched_cost_timing','D1',min(512,n)))['x'][:,0];x=np.tile(dev,(int(np.ceil(4*n/len(dev))),1,1))[:4*n]
    for seed in SEEDS:
        b=joblib.load(MOD/f'main_{seed}.pkl');ans={};refs={}
        for ref in ('R_CONTINUE_TAPER4D','S_ERROR'):
            refs[ref]=[run(ref,b,x)[1] for j in range(3)]
        for arm in (*LOSSES,*SELECT):
            ref='S_ERROR' if arm in SELECT else 'R_CONTINUE_TAPER4D'
            cap=float(np.median([v['actual_total_s'] for v in refs[ref]]))
            reserve=float(np.median([v['score_s'] for v in refs[ref]]))
            mdl,stats=run(arm,b,x,cap,reserve);ans[arm]=stats
            if mdl is not None:torch.save(mdl.state_dict(),MOD/f'cost_{seed}_{arm}.pt')
        write_json(OUT/f'cost_{seed}.json',dict(seed=seed,eligible_checkpoints=list(range(25,201,25)),reference=refs,arms=ans,device='one CPU thread, affinity-set',paid_usd=0))
        print('matched clock complete',seed,flush=True)
if __name__=='__main__':main()

