"""Time specific selection, rendering, repair and scoring at the random policy's online budget."""
import copy
import time
import types
import joblib
import torch
from pci4io import *
from altlaw import render
from data import setup,take
from labels import blockset,diversity,evaluate,metrics,obs,signature
from label4 import METHODS
import models

def choose(name,b,scorer,factual,order):
    if name=='random':
        return order[:819]
    x=obs(factual,b['model'])
    if name=='diversity':
        return diversity(x,order)
    blocks=blockset(x,order)
    if name=='random_blocks':
        rng=np.random.default_rng(int(sha('4blocks'+str(order[:12].tolist()))[:14],16))
        return blocks[rng.permutation(len(blocks))[:7]].ravel()
    sig=signature(x,blocks)
    score=scorer.predict(sig)
    if name=='batch_gain':
        return blocks[np.argsort(-score,kind='stable')[:7]].ravel()
    norm=(sig-sig.mean(0))/np.maximum(sig.std(0),1e-4)
    dist=np.sqrt(((norm[:,None]-norm[None,:])**2).mean(2))
    score=(score-score.mean())/max(1e-8,score.std())
    picks=[]
    for _ in range(7):
        rank=score.copy()
        if picks:rank+=.7*np.min(dist[:,picks],axis=1)
        rank[picks]=-np.inf
        picks.append(int(rank.argmax()))
    return blocks[picks].ravel()

def main(seed):
    torch.set_num_threads(1)
    clock=time.process_time
    models.time=types.SimpleNamespace(perf_counter=clock)
    tests=[render(setup('pci4/labels/final',p,768),True) for p in ['T1','T2','T3','T4']]
    b=joblib.load(BASE/'models'/f'main_{seed}.pkl')
    scorer=joblib.load(V3/'results'/f'label_scorer_{seed}.joblib')
    meta=json.loads((V3/'results'/f'label_design_check_{seed}.json').read_text())['meta_cpu_seconds']
    warm=render(setup('pci4/cost_warmup','T1',144))
    obs(warm,b['model']);models.repair(b['model'],warm,b['U'],seed,'R_PAIRED_ALL')
    initial=evaluate(b['model'],tests)
    for pool in range(6):
        path=RES/f'label_cost_{seed}_{pool}.csv'
        raw=setup('pci4/labels/pool/'+str(pool),'T1',4096);factual=render(raw,True)
        order=np.random.default_rng(440000+seed+pool).permutation(4096)
        recorded=np.load(RES/f'label_{seed}_{pool}.npz');rows=[];outputs={}
        arms=['random',*np.random.default_rng(seed+pool).permutation(METHODS[1:])]
        for arm in arms:
            start=clock();idx=choose(arm,b,scorer,factual,order)
            idx=idx[np.argsort(raw['ids'][idx],kind='stable')]
            np.testing.assert_array_equal(raw['ids'][idx],recorded[f'ids_{arm}_819'])
            learn=render(take(raw,idx));prep=clock()-start
            net,trace,states=models.repair(b['model'],learn,b['U'],seed,'R_PAIRED_ALL',True)
            tick=clock();fixed=evaluate(net,tests);score_s=clock()-tick
            delta=np.max(abs(fixed-recorded[f'p_{arm}_819']))
            assert delta<1e-4
            if arm=='random':budget=prep+trace[-1][1]+score_s
            for regime in ('online','cold'):
                extra=meta if regime=='cold' and arm.startswith('batch_gain') else 0
                steps=max([step for step,t in trace if prep+t+score_s+extra<=budget+1e-8],default=0)
                if steps==200:pred=fixed
                elif steps==0:pred=initial
                else:
                    smaller=copy.deepcopy(net);smaller.load_state_dict(states[steps]);pred=evaluate(smaller,tests)
                outputs[regime+'_'+arm]=pred
                rows.append(dict(seed=seed,pool=pool,method=arm,regime=regime,steps=steps,ood=metrics(pred,tests)[-1],fixed_pred_delta_A=delta,
                                 prep_s=prep,training_s=trace[-1][1],scoring_s=score_s,prior_scorer_s=extra,random_budget_s=budget))
        pd.DataFrame(rows).to_csv(path,index=False);save_npz(path.with_suffix('.npz'),**outputs)
        print(seed,pool,flush=True)
if __name__=='__main__':main(int(sys.argv[1]))
