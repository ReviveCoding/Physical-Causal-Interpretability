import warnings,time,joblib,sys
import numpy as np,torch
from scipy.optimize import minimize_scalar
from scipy.special import softmax
from sklearn.linear_model import LogisticRegression,Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import log_loss
from sklearn.exceptions import ConvergenceWarning
from data import *
from models import *
warnings.filterwarnings('ignore',category=ConvergenceWarning)
MOD=ROOT/'models';MOD.mkdir(exist_ok=True)
def since(t):return time.perf_counter()-t
def log(*x):print(*x,flush=True)
def subset_fold(d):
    return np.array([int(h[:8],16)%5 for h in d['ids']])
def prep_set(prefix,panel='T1'):
    out={};cost={}
    for name,n in [('initial',3072),('discover',2048),('loss',4096),('pool',4096),('dev',512),('cal',512)]:
        start=time.perf_counter()
        # Pool retains only completed factual observations prior to selection.
        data=setup(prefix+'/'+name,panel,n,initializer=name=='initial')
        out[name]=realize(data,base_only=name=='pool')
        cost[name]=since(start)
    return out,cost

def fitted_risk(Z,lab,zc,lc):
    if len(np.unique(lab))<2:
        return dict(const=float(np.mean(lab)),fit=None,cal=None)
    fit=make_pipeline(StandardScaler(),LogisticRegression(C=1,max_iter=1000)).fit(Z,lab)
    fitcal=LogisticRegression(C=1e6,max_iter=1000).fit(fit.decision_function(zc)[:,None],lc) if len(np.unique(lc))>1 else None
    return dict(fit=fit,cal=fitcal)
def risk(obj,z):
    if obj['fit'] is None:return np.full(len(z),obj['const'])
    if obj['cal'] is None:return obj['fit'].predict_proba(z)[:,1]
    r=obj['fit'].decision_function(z)
    return obj['cal'].predict_proba(r[:,None])[:,1]
def train_all(seed,D,cost,base_id='main',lite=False):
    start=time.perf_counter()
    inn,di,ld,pool,dev,cal=[D[k] for k in ('initial','discover','loss','pool','dev','cal')]
    t=time.perf_counter();baseline=train_base(inn,seed); common=since(t)
    erm=train_base(inn,seed,False) if not lite else None
    t=time.perf_counter();U=alignment(baseline,di,seed);ucost=since(t)
    h=encode(baseline,di['x'][:,0]);center=h.mean(0); probe=fit_probe(h,di['q'][:,0])
    short=fit_shortcuts(di,seed)
    shared=pooled(baseline,di)
    others={} if lite else {**{f'rank{r}':alignment(baseline,di,seed,rank=r) for r in (1,2,8)},'shuffled':alignment(baseline,di,seed,shuffle=True),'alternate':alignment(baseline,di,seed,location='pre')}
    probe_null=fit_probe(h,di['q'][rng('nullprobe',seed).permutation(len(h)),0])
    knn=NearestNeighbors(n_neighbors=1).fit(h)
    ddev=encode(baseline,dev['x'][:,0]);thr=float(np.quantile(knn.kneighbors(ddev)[0],.99))
    base=dict(model=baseline,U=U,center=center,probe=probe,probe_null=probe_null,short=short,shared=shared,others=others,seed=seed,knn=knn,offthr=thr,erm=erm)
    t=time.perf_counter()
    fold=subset_fold(di); ys=np.empty(len(h));xo=None;xd=None
    for j in range(5):
        tr=take(di,fold!=j);te=take(di,fold==j)
        uu=alignment(baseline,tr,seed+100+j)
        pr=fit_probe(h[fold!=j],tr['q'][:,0]);c=h[fold!=j].mean(0)
        b,v=sel_vectors(baseline,te,uu,c,pr);ys[fold==j]=sel_target(baseline,te,uu)
        if xo is None:xo=np.empty((len(h),b.shape[1]));xd=np.empty((len(h),v.shape[1]))
        xo[fold==j]=b;xd[fold==j]=v
    oofcost=since(t);t=time.perf_counter()
    vo,vd=sel_vectors(baseline,pool,U,center,probe);so=make_pipeline(StandardScaler(),Ridge(alpha=2)).fit(xo,ys);sd=make_pipeline(StandardScaler(),Ridge(alpha=2)).fit(xd,ys)
    es=np.abs(pool['y'][:,0]-basic(pool,baseline)[:,-1]);scoretime=since(t)
    sv={'S_RANDOM':np.zeros(len(pool['ids'])),'S_ERROR':es,'S_OBSERVABLE':so.predict(vo),'S_DIAGNOSTIC':sd.predict(vd)}
    results={};qualified={};selector_ids={}
    inputs={}
    for name in SELECT:
        tt=time.perf_counter()
        ties=np.array([digest('selector_random' if name=='S_RANDOM' else 'tie',seed,i) for i in pool['ids']])
        ix=np.lexsort((ties,-sv[name]))[:819]
        selector_ids[name]=pool['ids'][ix].tolist()
        ds=take(pool,ix);raw={key:ds[key] for key in ('ids','q','cap','cmd','noise','mask','ax','sub','panel')}
        inputs[name]=realize(raw)
        qualified[name]=since(tt)
    # Total clock includes information actually required by each arm; common initialization separately recorded.
    timer={}
    for arm in list(LOSSES)+list(SELECT):
        d=inputs[arm] if arm in SELECT else ld
        name='R_PAIRED_ALL' if arm in SELECT else arm
        m,trace,ck=repair(baseline,d,U,seed,name,True)
        # Cache fitted step snapshots. These also permit exact replay for a future cost threshold.
        states=MOD/(base_id+'_'+str(seed)+'_'+arm+'.pt')
        torch.save(ck,states)
        results[arm]=m
        overhead=(cost['pool']+qualified[arm]) if arm in SELECT else cost['loss']
        if arm=='R_MULTI_MECH':overhead+=cost['discover']+ucost
        if arm=='S_ERROR':overhead+=scoretime
        if arm in ('S_OBSERVABLE','S_DIAGNOSTIC'):overhead+=cost['discover']+oofcost+scoretime
        if arm=='S_DIAGNOSTIC':overhead+=ucost
        timer[arm]={'trace':trace,'overhead_s':overhead,'cpu_fixed_s':trace[-1][1]+overhead}
    # Three independent timings of registered references at full workload.
    for a in ('R_CONTINUE_TAPER4D','S_ERROR'):
        arr=[timer[a]['cpu_fixed_s']]
        if not lite:
            for rep in range(2):
                d=inputs[a] if a in SELECT else ld
                _,tt,_=repair(baseline,d,U,seed,'R_PAIRED_ALL' if a in SELECT else a)
                arr.append(timer[a]['overhead_s']+tt[-1][1])
        timer[a]['reference_dev_repeats_s']=arr
    ch=encode(baseline,cal['x'][:,0]);zz=basic(di,baseline,h);cc=basic(cal,baseline,ch)
    label=(np.abs(di['y'][:,0]-zz[:,-1])>=2).astype(int)
    clabel=(np.abs(cal['y'][:,0]-cc[:,-1])>=2).astype(int)
    X=np.column_stack([zz,extra(h,U,center,probe)]);XC=np.column_stack([cc,extra(ch,U,center,probe)])
    tri=[fitted_risk(zz,label,cc,clabel),fitted_risk(X,label,XC,clabel)]
    cause=sensitivity(di);ccause=sensitivity(cal)
    cm=make_pipeline(StandardScaler(),LogisticRegression(C=1,max_iter=1000)).fit(X,cause)
    logits=cm.decision_function(XC);known_causes=set(ccause)<=set(cm.classes_)
    def temp_loss(T):
        return log_loss(ccause,softmax(logits/T,axis=1),labels=cm.classes_) if known_causes else 1e6
    temp=float(minimize_scalar(temp_loss,bounds=(.2,8),method='bounded').x)
    base.update(repairs=results,tri=tri,cause=cm,temp=temp,scorers=(so,sd),timings=timer,base_train_s=common,alignment_s=ucost,discovery_oof_s=oofcost)
    if not lite:
        t=time.perf_counter()
        base['refitted']={arm:alignment(m,di,seed) for arm,m in results.items()}
        base['refit_s']=since(t)
    joblib.dump(base,MOD/(base_id+'_'+str(seed)+'.pkl'),compress=2)
    write_json(OUT/(base_id+'_training_'+str(seed)+'.json'),dict(seed=seed,seconds=since(start),sizes={k:len(d['ids']) for k,d in D.items()},timings=timer,selected=selector_ids,new_labels_per_selector=2457,base_train_s=common,alignment_s=ucost,discovery_oof_s=oofcost,train_data_sec=cost))
    log(base_id,seed,'training complete',round(since(start),1))
if __name__=='__main__':
    label=sys.argv[1] if len(sys.argv)>1 else 'main'
    ps='proxy_train' if label=='proxy' else 'T1'
    D,cost=prep_set(label,ps)
    if label=='main':bind_median(D['initial'])
    for seed in SEEDS:
        if not (MOD/(label+'_'+str(seed)+'.pkl')).exists():train_all(seed,D,cost,label,lite=label=='proxy')

