"""Warm-process replay of selection, predictions and CPU budget across all five arms."""
import copy
import json
import time
import types

import joblib
import numpy as np
import pandas as pd
import torch

from pci3_io import BASE, RES, ci, sha
from data import realize, setup, take
from labels import ARMS, choose, evaluate, metrics, obs
import models


def main():
    clock=time.process_time
    torch.set_num_threads(1)
    models.time=types.SimpleNamespace(perf_counter=clock)
    panels=[realize(setup("pci3/labels/final",p,1024),True) for p in ("T1","T2","T3","T4")]
    warm=setup("pci3/labels/meta_pool/0","T1",144)
    total=[]
    for seed in (17,43,97):
        b=joblib.load(BASE/f"models/main_{seed}.pkl")
        scorer=joblib.load(RES/f"label_scorer_{seed}.joblib")
        meta=json.loads((RES/f"label_design_check_{seed}.json").read_text())["meta_cpu_seconds"]
        obs(realize(warm,True),b["model"])
        models.repair(b["model"],realize(warm),b["U"],seed,"R_PAIRED_ALL")
        initial=evaluate(b["model"],panels)
        for pool in range(6):
            cache=RES/f"cost_checkpoint_{seed}_{pool}.csv"
            if cache.exists():
                total.append(pd.read_csv(cache));continue
            raw=setup(f"pci3/labels/pool/{pool}","T1",4096);base=realize(raw,True)
            order=np.random.default_rng(8591+pool+seed).permutation(4096)
            limits={};records=[]
            with np.load(RES/f"label_pool_{pool}_{seed}.npz") as recorded:
                for arm in ARMS:
                    start=clock();idx=choose(arm,b,scorer,base,order);selection=clock()-start
                    ids=raw["ids"][idx];assert np.array_equal(ids,recorded["ids_"+arm])
                    for j in range(2):
                        start=clock()
                        perm=np.argsort(ids if not j else [sha("order3|"+v) for v in ids],kind="stable")
                        train=realize(take(raw,idx[perm]));prep=clock()-start+selection
                        model,trace,states=models.repair(b["model"],train,b["U"],seed,"R_PAIRED_ALL",True)
                        tick=clock();pred=evaluate(model,panels);infer=clock()-tick
                        delta=float(np.max(np.abs(pred-recorded[f"{arm}_{j}_fixed"])))
                        assert delta<1e-4
                        if arm=="random":limits[j]=prep+trace[-1][1]+infer
                        for regime in ("online","cold"):
                            extra=meta if regime=="cold" and arm.startswith("batch_gain") else 0.
                            step=max([s for s,t in trace if prep+t+infer+extra<=limits[j]+1e-8],default=0)
                            if step==200:forecast=pred
                            elif step==0:forecast=initial
                            else:
                                smaller=copy.deepcopy(model);smaller.load_state_dict(states[step])
                                forecast=evaluate(smaller,panels)
                            records.append(dict(pool=pool,seed=seed,order=j,mode=regime,method=arm,steps=step,
                                ood=metrics(forecast,panels)[-1],fixed_max_prediction_delta_A=delta,
                                preparation_s=prep,training_s=trace[-1][1],scoring_s=infer,budget_s=limits[j]))
            frame=pd.DataFrame(records);frame.to_csv(cache,index=False);total.append(frame)
            print("Warm CPU replay",seed,pool+1,flush=True)
    df=pd.concat(total);df.to_csv(RES/"label_warm_cost.csv",index=False)
    g=df.groupby(["mode","method","pool"]).ood.mean().unstack("method");rows=[]
    for mode in ("online","cold"):
        for arm in ARMS[1:]:
            gap=g.loc[mode,arm]-g.loc[mode,"random"];lo,hi=ci(gap)
            rows.append(dict(mode=mode,method=arm,delta=gap.mean(),lo=lo,hi=hi,wins=int((gap<0).sum()),pools=len(gap)))
    pd.DataFrame(rows).to_csv(RES/"label_warm_cost_contrasts.csv",index=False)


if __name__=="__main__":
    main()
