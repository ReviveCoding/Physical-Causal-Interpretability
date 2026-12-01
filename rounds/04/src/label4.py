import argparse,time,joblib,torch
from pci4io import *
from altlaw import render
from data import setup,take
from labels import obs,signature,blockset,metrics,evaluate
from models import repair
METHODS=('random','random_blocks','diversity','batch_gain','batch_gain_diverse')
def diverse_picks(z,score,count=7):
    """Greedy diversity without materializing every pair of block distances."""
    picks=[];nearest=None
    for _ in range(count):
        rank=score.copy()
        if picks:
            distance=np.sqrt(((z-z[picks[-1]])**2).mean(1))
            nearest=distance if nearest is None else np.minimum(nearest,distance)
            rank+=.7*nearest
        rank[picks]=-np.inf;picks.append(int(rank.argmax()))
    return picks
def ranks(f,order,scorer):
    b=blockset(f,order)
    sig=signature(f,b);score=scorer.predict(sig);z=(sig-sig.mean(0))/np.maximum(sig.std(0),1e-4)
    score=(score-score.mean())/max(1e-8,score.std());picks=diverse_picks(z,score)
    cells=np.column_stack([np.digitize(f[:,0],[1,5,12,20,28]),np.digitize(f[:,4],[-2,-.2,.2,2]),np.digitize(f[:,5],[12,20,28]),np.digitize(f[:,10],[.5,2])])
    _,inv=np.unique(cells,axis=0,return_inverse=True);seen={};counts=[]
    for i in order:
        cell=inv[i];counts.append(seen.get(cell,0));seen[cell]=counts[-1]+1
    r=np.random.default_rng(int(sha('4blocks'+str(order[:12].tolist()))[:14],16))
    return dict(random=order,random_blocks=b[r.permutation(len(b))].ravel(),diversity=order[np.argsort(counts,kind='stable')],
                batch_gain=b[np.argsort(-score,kind='stable')].ravel(),batch_gain_diverse=b[picks].ravel())
def main(seed):
    torch.set_num_threads(1)
    b=joblib.load(BASE/'models'/f'main_{seed}.pkl');scorer=joblib.load(V3/'results'/f'label_scorer_{seed}.joblib')
    earlier=np.load(V3/'results'/f'label_meta_{seed}.npz');prior=set(earlier['source_ids'].ravel())|set(earlier['validation_ids'].ravel())
    oldtest=np.load(V3/'results/label_test.npz');prior.update(oldtest['ids'].ravel())
    tests=[render(setup('pci4/labels/final',p,768),True) for p in ['T1','T2','T3','T4']]
    testsids=np.stack([p['ids'] for p in tests]);assert not set(testsids.ravel())&prior
    if seed==17:save_npz(RES/'label_truth.npz',ids=testsids,y=np.stack([p['y'][:,0] for p in tests]),sub=np.stack([p['sub'] for p in tests]))
    for pool in range(6):
        out=RES/f'label_{seed}_{pool}.npz';tab=RES/f'label_{seed}_{pool}.csv'
        if out.exists() and tab.exists():continue
        raw=setup('pci4/labels/pool/'+str(pool),'T1',4096);fact=render(raw,True)
        assert not set(raw['ids'])&(set(testsids.ravel())|prior)
        tick=time.process_time();f=obs(fact,b['model']);rank=ranks(f,np.random.default_rng(440000+seed+pool).permutation(len(f)),scorer)
        rank_cpu=time.process_time()-tick;rows=[];saved={};cache={}
        for n in [117,351,819]:
            for method in METHODS:
                idx=rank[method][:n];idx=idx[np.argsort(raw['ids'][idx],kind='stable')]
                key=tuple(idx.tolist());saved[f'ids_{method}_{n}']=raw['ids'][idx]
                if key not in cache:
                    begin=time.process_time();data=render(take(raw,idx));model,_,_=repair(b['model'],data,b['U'],seed,'R_PAIRED_ALL')
                    predictions=evaluate(model,tests);cpu=time.process_time()-begin;cache[key]=(predictions,cpu)
                pr,cpu=cache[key];saved[f'p_{method}_{n}']=pr
                rows.append(dict(seed=seed,pool=pool,budget=n,method=method,train_and_evaluation_cpu_s=cpu,shared_all_rank_cpu_s=rank_cpu,**dict(zip(['T1','T2','T3','T4','ood'],metrics(pr,tests)))))
        save_npz(out,**saved);pd.DataFrame(rows).to_csv(tab,index=False);print('label',seed,pool,flush=True)
if __name__=='__main__':
    cli=argparse.ArgumentParser();cli.add_argument('seed',type=int);main(cli.parse_args().seed)
