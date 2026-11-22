"""Compare label acquisition with true, independently measured batch-training gains."""
import argparse,copy,json,time,types
import numpy as np,pandas as pd,torch,joblib
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from pci3_io import BASE,RES,save,sha
from data import setup,realize,take
import models
from models import forecast,repair

ARMS=("random","diversity","random_blocks","batch_gain","batch_gain_diverse")
clock=time.process_time

def obs(d,model):
    x=d["x"][:,0];c=x[:,:8,1]*32;p=x[:,:,0]*32
    y=d["y"][:,0];pred=forecast(model,x)
    return np.column_stack([c[:,-1],c[:,-2],c.mean(1),c.std(1),c[:,-1]-c[:,-3],
            p[:,-1],p[:,-1]-p[:,-2],p.std(1),pred,y-pred,np.abs(y-pred)])

def blockset(features,order):
    # Local groups on one observable, randomly interleaved between complementary regimes.
    parts=np.array_split(order[:4095],5)
    blocks=[]
    for j,sub in enumerate(parts):
        idx=sub[np.argsort(features[sub,[0,4,5,7,10][j]],kind="stable")]
        blocks.extend(np.split(idx,7))
    return np.array(blocks)

def signature(x,blocks):
    g=x[blocks]
    return np.column_stack([g.mean(1),g.std(1),np.quantile(g,.25,axis=1),np.quantile(g,.75,axis=1)])

def diversity(x,order):
    cells=np.column_stack([np.digitize(x[:,0],[1,5,12,20,28]),np.digitize(x[:,4],[-2,-.2,.2,2]),
                           np.digitize(x[:,5],[12,20,28]),np.digitize(x[:,10],[.5,2])])
    _,inv=np.unique(cells,axis=0,return_inverse=True);seen={};rank=[]
    for idx in order:
        c=inv[idx];rank.append(seen.get(c,0));seen[c]=seen.get(c,0)+1
    return order[np.argsort(rank,kind="stable")[:819]]

def evaluate(model,panels):
    return np.stack([forecast(model,p["x"][:,0]) for p in panels])

def metrics(pred,panels):
    out=[]
    for i,p in enumerate(panels):
        e=np.abs(pred[i]-p["y"][:,0])
        out.append(float(e.mean()) if i<2 else float(np.mean([e[p["sub"]==j].mean() for j in range(3)])))
    return [*out,float(np.mean(out[1:]))]

def prepare(seed,b):
    start=clock()
    val=[realize(setup("pci3/labels/meta_eval",p,256),True) for p in ["T1","D2","D3","D4"]]
    initial=metrics(evaluate(b["model"],val),val)[-1];xx=[];yy=[];fold=[];ids=[]
    for k in range(4):
        raw=setup(f"pci3/labels/meta_pool/{k}","T1",4096);base=realize(raw,True)
        feat=obs(base,b["model"]);r=np.random.default_rng(985+k)
        blocks=blockset(feat,r.permutation(len(feat)));selected=r.choice(len(blocks),12,replace=False)
        for ix in selected:
            idx=blocks[ix];ss=raw["ids"][idx]
            ordered=idx[np.argsort(ss,kind="stable")]
            model,_,_=repair(b["model"],realize(take(raw,ordered)),b["U"],seed,"R_PAIRED_ALL")
            yy.append(initial-metrics(evaluate(model,val),val)[-1]);xx.append(signature(feat,idx[None])[0])
            fold.append(k);ids.append(ss)
    xx,yy,fold=np.array(xx),np.array(yy),np.array(fold)
    def fit(x,y):return make_pipeline(StandardScaler(),Ridge(alpha=32)).fit(x,y)
    oof=np.zeros(len(yy))
    for k in range(4):
        m=fold!=k;oof[~m]=fit(xx[m],yy[m]).predict(xx[~m])
    model=fit(xx,yy);cost=clock()-start
    np.savez_compressed(RES/f"label_meta_{seed}.npz",source_ids=np.stack(ids),features=xx,gain=yy,oof=oof,fold=fold,
                        validation_ids=np.stack([p["ids"] for p in val]))
    return model,cost,float(spearmanr(yy,oof).statistic)

def choose(arm,b,scorer,base,order):
    if arm=="random":return order[:819]
    x=obs(base,b["model"])
    if arm=="diversity":return diversity(x,order)
    blocks=blockset(x,order)
    if arm=="random_blocks":
        rng=np.random.default_rng(int(sha("uniform_blocks|"+str(order[:12].tolist()))[:14],16))
        return blocks[rng.choice(len(blocks),7,replace=False)].ravel()
    sig=signature(x,blocks);score=scorer.predict(sig)
    if arm=="batch_gain":return blocks[np.argsort(-score,kind="stable")[:7]].ravel()
    standardized=(sig-sig.mean(0))/np.maximum(sig.std(0),1e-4)
    dist=np.sqrt(np.maximum(0,((standardized[:,None]-standardized[None,:])**2).mean(2)))
    score=(score-score.mean())/max(1e-8,score.std());chosen=[]
    for _ in range(7):
        rank=score.copy()
        if chosen:rank+=.7*np.min(dist[:,chosen],axis=1)
        rank[chosen]=-np.inf;chosen.append(int(np.argmax(rank)))
    return blocks[chosen].ravel()

def main(seed):
    torch.set_num_threads(1)
    models.time=types.SimpleNamespace(perf_counter=clock)
    b=joblib.load(BASE/"models"/f"main_{seed}.pkl")
    checkpoint=RES/f"label_meta_checkpoint_{seed}.json"
    if checkpoint.exists():
        state=json.loads(checkpoint.read_text());cold=state["cpu_seconds"];rho=state["rho"]
        scorer=joblib.load(RES/f"label_scorer_{seed}.joblib")
    else:
        scorer,cold,rho=prepare(seed,b)
        joblib.dump(scorer,RES/f"label_scorer_{seed}.joblib")
        save(checkpoint,{"cpu_seconds":cold,"rho":rho})
    panels=[realize(setup("pci3/labels/final",p,1024),True) for p in ["T1","T2","T3","T4"]]
    if seed==17:np.savez_compressed(RES/"label_test.npz",ids=np.stack([d["ids"] for d in panels]),truth=np.stack([d["y"][:,0] for d in panels]),sub=np.stack([d["sub"] for d in panels]))
    base_pred=evaluate(b["model"],panels);all_records=[];all_timings=[]
    for pool in range(6):
        checkpoint=RES/f"label_checkpoint_{pool}_{seed}.json"
        if checkpoint.exists():
            state=json.loads(checkpoint.read_text())
            all_records.extend(state["records"]);all_timings.extend(state["timings"])
            continue
        records=[];timings=[]
        raw=setup(f"pci3/labels/pool/{pool}","T1",4096);base=realize(raw,True)
        order=np.random.default_rng(8591+pool+seed).permutation(4096);arrays={}
        budget={}
        for arm in ARMS:
            tick=clock();idx=choose(arm,b,scorer,base,order);selection=clock()-tick
            assert len(np.unique(idx))==819
            ids=raw["ids"][idx];arrays["ids_"+arm]=ids
            for j in [0,1]:
                t=clock()
                permutation=np.argsort(ids if j==0 else [sha("order3|"+v) for v in ids],kind="stable")
                data=realize(take(raw,idx[permutation]));prep=selection+clock()-t
                model,trace,ck=repair(b["model"],data,b["U"],seed,"R_PAIRED_ALL",True)
                t=clock();full=evaluate(model,panels);inference=clock()-t
                if arm=="random":budget[j]=prep+trace[-1][1]+inference
                for mode in ["fixed","online","cold"]:
                    extra=cold if mode=="cold" and arm.startswith("batch_gain") else 0
                    steps=200 if mode=="fixed" else max([s for s,elapsed in trace if prep+elapsed+inference+extra<=budget[j]+1e-8],default=0)
                    if steps==200:pr=full
                    elif steps==0:pr=base_pred
                    else:
                        copy_model=copy.deepcopy(model);copy_model.load_state_dict(ck[steps]);pr=evaluate(copy_model,panels)
                    vals=metrics(pr,panels);arrays[f"{arm}_{j}_{mode}"]=pr
                    records.append(dict(pool=pool,seed=seed,order=j,method=arm,mode=mode,steps=steps,
                                        **dict(zip(["T1","T2","T3","T4","ood"],vals))))
                timings.append(dict(pool=pool,seed=seed,order=j,method=arm,prep=prep,train=trace[-1][1],inference=inference,budget=budget[j],meta=cold if arm.startswith("batch_gain") else 0))
        np.savez_compressed(RES/f"label_pool_{pool}_{seed}.npz",**arrays)
        save(checkpoint,{"records":records,"timings":timings})
        all_records.extend(records);all_timings.extend(timings)
        print(f"label seed {seed}, pool {pool+1}/6",flush=True)
    pd.DataFrame(all_records).to_csv(RES/f"label_metrics_{seed}.csv",index=False)
    pd.DataFrame(all_timings).to_csv(RES/f"label_time_{seed}.csv",index=False)
    save(RES/f"label_design_check_{seed}.json",{"proxy_batches":48,"updates_per_meta_batch":200,"proxy_rank_correlation":rho,"meta_cpu_seconds":cold,"fits":60})
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("seed",type=int);main(p.parse_args().seed)
