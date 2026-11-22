import copy, json, math, time
from pathlib import Path
import numpy as np,pandas as pd,joblib,torch
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import Ridge
from followup_io import BASE,RES,DATA,save,hashed
from data import setup,realize,take,digest
from models import SEEDS,encode,read,forecast,sel_vectors,repair
NAMES=['random','strat_random','strat_old_obs','strat_old_internal','strat_gain_obs','strat_gain_internal']
CLOCK=time.perf_counter

def proxy_targets(b,d,proxy):
    h=encode(b['model'],d['x']);yp=read(b['model'],h)
    hx=encode(b['model'],proxy['x'][:,0]);ypx=read(b['model'],hx)
    fold=np.array([int(s[:8],16)%5 for s in d['ids']])
    vf=np.array([int(s[:8],16)%5 for s in proxy['ids']])
    target=np.empty(len(h))
    for j in range(5):
        train=fold!=j;cand=np.flatnonzero(~train);val=vf==j
        sc=StandardScaler().fit(h[train].reshape(-1,h.shape[-1]))
        def phi(x):
            orig=x.shape;flat=sc.transform(x.reshape(-1,orig[-1])).reshape(orig)
            return np.concatenate([np.ones(orig[:-1]+(1,)),flat],-1)
        x=phi(h[train]).reshape(-1,h.shape[-1]+1);y=(d['y'][train]-yp[train]).ravel()
        a=x.T@x+8*np.eye(x.shape[-1]);iv=np.linalg.inv(a);beta=iv@(x.T@y)
        vx=phi(hx[val]);err=proxy['y'][val,0]-ypx[val]-vx@beta
        before=np.mean(abs(err))
        # Candidate factual label is available before acquisition. First condition the same readout on it.
        for idx in np.array_split(cand,10):
            X=phi(h[idx]);Y=d['y'][idx]-yp[idx]
            z=X[:,0];az=z@iv;den=1+np.sum(az*z,axis=1)
            bi=beta+(Y[:,0]-z@beta)[:,None]*az/den[:,None]
            inv=iv[None,:,:]-az[:,:,None]*az[:,None,:]/den[:,None,None]
            orig_err=(proxy['y'][val,0]-ypx[val])[None,:]-bi@vx.T
            new=X[:,1:];v=inv@new.transpose(0,2,1)
            sysm=np.eye(3)+new@v
            resid=Y[:,1:]-(new@bi[:,:,None])[:,:,0]
            db=(v@np.linalg.solve(sysm,resid[:,:,None]))[:,:,0]
            target[idx]=np.mean(np.abs(orig_err)-np.abs(orig_err-db@vx.T),axis=1)
    assert np.isfinite(target).all()
    return target

def prep_meta(b,d,proxy,seed):
    t=CLOCK();so,sd=sel_vectors(b['model'],d,b['U'],b['center'],b['probe'])
    y=proxy_targets(b,d,proxy)
    fits=[make_pipeline(StandardScaler(),Ridge(alpha=8)).fit(x,y) for x in (so,sd)]
    np.savez_compressed(RES/f'acq_utility_{seed}.npz',ids=d['ids'],target=y)
    return fits,CLOCK()-t

def quota_order(raw,score,seed,arm):
    random=arm in ('random','strat_random')
    ties=np.array([digest('selector_random' if random else 'tie',seed,i) for i in raw['ids']])
    order=np.lexsort((ties,-score))
    if arm=='random':return order[:819]
    pair=raw['ax'][:,0]*3+raw['ax'][:,1]
    cell=pair*10+raw['cmd'][:,-1].astype(int)//8
    vals,counts=np.unique(cell,return_counts=True);q=counts*819//len(cell)
    extra=np.lexsort((vals,-(counts*819%len(cell))))[:819-q.sum()]
    q[extra]+=1
    use=np.zeros(len(cell),bool)
    for v,n in zip(vals,q):use[order[cell[order]==v][:n]]=True
    ix=order[use[order]]
    assert len(ix)==819
    return ix

def align_proxy(ds):
    return {k:np.concatenate([x[k] for x in ds]) for k in ('ids','x','y')}

def test(model,panels):
    result=[]
    for p,d in panels.items():
        y=forecast(model,d['x'][:,0]);result.append(y)
    return np.stack(result)

def main():
    torch.set_num_threads(1)
    panels={p:realize(setup('pci_v2/acq/final',p,1024),True) for p in ('T1','T2','T3','T4')}
    np.savez_compressed(RES/'acq_test.npz',truth=np.stack([x['y'][:,0] for x in panels.values()]),ids=np.stack([x['ids'] for x in panels.values()]),sub=np.stack([x['sub'] for x in panels.values()]))
    t=CLOCK();disc=realize(setup('main/discover','T1',2048))
    proxies=align_proxy([realize(setup('pci_v2/acq/proxy',p,384),True) for p in ['D2','D3','D4']])
    meta_data_cost=CLOCK()-t
    for seed in SEEDS:
        b=joblib.load(BASE/'models'/f'main_{seed}.pkl')
        gains,cost=prep_meta(b,disc,proxies,seed)
        refs=b['scorers']
        for pool in range(6):
            fp=RES/f'acq_pool_{pool}_{seed}.npz'
            if fp.exists() and fp.with_suffix('.json').exists():continue
            t=CLOCK();raw=setup('pci_v2/acq/pool/'+str(pool),'T1',4096);d=realize(raw,True);common=CLOCK()-t
            order=np.random.default_rng(2721+seed+pool).permutation(NAMES).tolist()
            full,clocked,details,ids={},{},{},{}
            zero=np.zeros(4096)
            # Benchmark matched budget before arm-order randomisation; repeat to reduce timer noise.
            baseline_times=[]
            for rep in range(3):
                t=CLOCK();ix=quota_order(raw,zero,seed,'random');ds=realize(take(raw,ix))
                m,tr,ck=repair(b['model'],ds,b['U'],seed,'R_PAIRED_ALL',True)
                test(m,panels);baseline_times.append(CLOCK()-t)
            budget=float(np.median(baseline_times))
            for arm in order:
                t=CLOCK()
                if arm in ('random','strat_random'):scores=zero
                else:
                    # Observable scorer has no dependence on the fitted internal probes.
                    if arm.endswith('obs'):
                        from models import basic
                        fact=basic(d,b['model'])
                        features=np.column_stack([fact,abs(d['y'][:,0]-fact[:,-1]),np.eye(3)[d['ax'][:,0]],np.eye(3)[d['ax'][:,1]]])
                    else:features=sel_vectors(b['model'],d,b['U'],b['center'],b['probe'])[1]
                    scorer=(gains if 'gain' in arm else refs)[0 if arm.endswith('obs') else 1]
                    scores=scorer.predict(features)
                ix=quota_order(raw,scores,seed,arm);ds=realize(take(raw,ix));prep=CLOCK()-t
                m,tr,ck=repair(b['model'],ds,b['U'],seed,'R_PAIRED_ALL',True)
                fstart=CLOCK();pr=test(m,panels);infer=CLOCK()-fstart
                cold=(cost+meta_data_cost if 'gain' in arm else float(b['discovery_oof_s']) if 'old' in arm else 0)
                details[arm]={'budget':budget,'reference_times':baseline_times,'online_prep':prep,'common_pool':common,'trace':tr,'inference':infer,'cold_meta_lower_bound':cold}
                full[arm]=pr;ids[arm]=raw['ids'][ix]
                for typ,over in [('online',0),('cold',cold)]:
                    valid=[s for s,elapsed in tr if prep+elapsed+infer+over<=budget]
                    n=max(valid,default=0);details[arm][typ+'_steps']=n
                    if n==200:v=pr
                    elif n==0:v=test(b['model'],panels)
                    else:
                        selected=copy.deepcopy(m);selected.load_state_dict(ck[n]);v=test(selected,panels)
                    clocked[typ+'_'+arm]=v
            np.savez_compressed(fp,**full,**clocked,**{'ids_'+a:v for a,v in ids.items()})
            save(fp.with_suffix('.json').name,details)
            print('acquisition complete',seed,pool,flush=True)
if __name__=='__main__':main()
