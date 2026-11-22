"""Measure the end-to-end CPU cost of candidate routing and a development-matched uniform budget."""
import time
from pci4io import *
from physical4 import build_data,coarse_priority,observable,available,solve,losses,sim,BANKS,N0,DISC

def observations(role,n,subsample):
    obs=[]
    for p in PANELS:
        d=build_data(role,p,n)
        for i,rid in enumerate(d['ids']):
            obs.append((rid,observable(d,i),available(d,i,'bms'),d['truth'][i]))
    obs.sort(key=lambda r:sha('router_batch|'+r[0]))
    return obs[::subsample]

def timed(obs,size=None):
    p=BANKS[0];out=[];ticks=time.process_time()
    for j in range(0,len(obs),48):
        batch=obs[j:j+48];cache=[];flag=np.zeros(len(batch),bool)
        if size is None:
            priorities=[]
            for _,v,bms,_ in batch:
                c,s=sim(p[:N0],v['cmd']);cache.append((c,s));priorities.append(coarse_priority(v,p[:N0],c,s,bms))
            flag[np.argsort(-np.array(priorities),kind='stable')[:len(batch)//2]]=True
        for i,(_,v,bms,_) in enumerate(batch):
            if size is not None:
                pars=p[:len(DISC)+size];c,s=sim(pars,v['cmd'])
            else:
                c,s=cache[i]
                pars=p if flag[i] else p[:N0]
                if flag[i]:
                    cc,ss=sim(pars[N0:],v['cmd']);c=np.concatenate([c,cc]);s=np.concatenate([s,ss])
            loss,mis=losses(c,s,pars,v,'long',bms,'fixed')
            out.append(solve(pars,c,s,v,loss,14,mis))
    return time.process_time()-ticks,np.array(out)
def main():
    dev=observations('development',96,4);test=observations('test',192,1)
    sizes=[2048,2304,2560,2816,3072,3328,3584,4096];records=[]
    # Warm the kernel once, then interleave methods to balance timing order.
    timed(dev[:4],1024)
    for rep in range(3):
        for pos in np.random.default_rng(570+rep).permutation(len(sizes)+1):
            size=None if pos==len(sizes) else sizes[pos]
            t,_=timed(dev,size);records.append(dict(split='dev',rep=rep,method='adaptive' if size is None else str(size),seconds=t,roots=len(dev)))
    devtimes=pd.DataFrame(records).groupby('method').seconds.median()
    under=[n for n in sizes if devtimes[str(n)]<=devtimes['adaptive']]
    chosen=max(under,default=min(sizes))
    mapping={'adaptive':None,'uniform_equal_candidates':2560,'uniform_dev_time_match':chosen,'dense':4096}
    predictions={};truth=np.stack([r[3] for r in test]);ids=np.array([r[0] for r in test])
    for rep in range(3):
        for name in np.random.default_rng(770+rep).permutation(list(mapping)):
            cost,out=timed(test,mapping[name])
            if name in predictions:np.testing.assert_allclose(predictions[name],out,rtol=0,atol=1e-10)
            predictions[name]=out;records.append(dict(split='test',rep=rep,method=name,seconds=cost,roots=len(test)))
    save_npz(RES/'timed_predictions.npz',ids=ids,truth=truth,**predictions)
    metrics={}
    for k,a in predictions.items():
        e=abs(a[:,:,0]-truth).mean(1);comp=e-abs(predictions['adaptive'][:,:,0]-truth).mean(1)
        metrics[k]=dict(mae=e.mean(),delta_vs_adaptive=comp.mean(),ci=cluster_interval(comp))
    pd.DataFrame(records).to_csv(RES/'timing_repeated.csv',index=False);save_json(RES/'timing_summary.json',dict(chosen_uniform=chosen,metrics=metrics))
if __name__=='__main__':main()
