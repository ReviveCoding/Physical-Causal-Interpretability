from itertools import permutations
import json
import numpy as np,pandas as pd
from followup_io import RES,save
SEEDS=(17,43,97);ARMS=['random','strat_random','strat_old_obs','strat_old_internal','strat_gain_obs','strat_gain_internal']
def boots(a,pair_axis=0):
    a=np.asarray(a);r=np.random.default_rng(38117);draw=[]
    for _ in range(50):
        ix=r.integers(0,len(a),(100,len(a)));draw.append(a[ix].mean(1))
    return np.quantile(np.concatenate(draw),[.025,.975],axis=0)
def acq():
    test=np.load(RES/'acq_test.npz');y=test['truth'];sub=test['sub'];ids=test['ids']
    assert len(set(ids.ravel()))==ids.size
    metrics=[];led=[];membership={};testids=set(ids.ravel())
    for j in range(6):
        allids=set()
        for seed in SEEDS:
            f=RES/f'acq_pool_{j}_{seed}.npz';d=np.load(f);du=json.loads(f.with_suffix('.json').read_text())
            for a in ARMS:
                s=set(d['ids_'+a]);assert len(s)==819 and not s&testids;allids|=s
                l=du[a];led.append(dict(pool=j,seed=seed,method=a,budget_s=l['budget'],prep_s=l['online_prep'],common_s=l['common_pool'],inference_s=l['inference'],train_s=l['trace'][-1][1],cold_meta_s=l['cold_meta_lower_bound'],online_steps=l['online_steps'],cold_steps=l['cold_steps']))
                for mode in ['fixed','online','cold']:
                    e=abs(d[(mode+'_' if mode!='fixed' else '')+a]-y)
                    panel=[float(e[h].mean()) if h<2 else float(np.mean([e[h,sub[h]==g].mean() for g in range(3)])) for h in range(4)]
                    metrics.append(dict(pool=j,seed=seed,method=a,mode=mode,T1=panel[0],T2=panel[1],T3=panel[2],T4=panel[3],ood=np.mean(panel[1:])))
        assert all(not allids&v for v in membership.values());membership[j]=allids
    df=pd.DataFrame(metrics);df.to_csv(RES/'acq_metrics.csv',index=False);pd.DataFrame(led).to_csv(RES/'acq_costs.csv',index=False)
    group=df.groupby(['mode','method','pool']).ood.mean().unstack('method')
    contrasts=[]
    for mode in df['mode'].unique():
        for a in ARMS:
            for ref in ['random','strat_random','strat_old_obs','strat_gain_obs']:
                if ref==a:continue
                val=(group.loc[mode,a]-group.loc[mode,ref]).to_numpy();lo,hi=boots(val)
                contrasts.append(dict(mode=mode,method=a,ref=ref,diff=val.mean(),pool_lo=lo,pool_hi=hi,winning_pools=int((val<0).sum()),pools=6))
    pd.DataFrame(contrasts).to_csv(RES/'acq_contrasts.csv',index=False)
def mech():
    q=json.loads((RES/'mechanism_calibration.json').read_text())['joint95_expansion'];metrics=[];comparisons=[];cells=[];allids=set()
    for pan in ['T1','T2','T3','T4','continuous','law_shift','identity','nuisance']:
        d=np.load(RES/('mechanism_'+pan+'.npz'));y=d['truth'];ids=set(d['ids']);assert not allids&ids;allids|=ids
        axis=d['axis'];v={};masks=[(axis==a)&(axis[:,::-1]==b) for a,b in permutations(range(3),2)]
        def equal(x):return np.mean([x[m].mean() for m in masks if m.any()])
        for name,c in q.items():
            point,lo,hi=np.moveaxis(d[name],2,0);e=abs(point-y);v[name]=e
            for typ,expand in [('raw',0),('cal',c)]:
                l=lo-expand;h=hi+expand;cover=(l<=y+1e-9)&(y<=h+1e-9);call=(l>0)|(h<0);sign=np.where(l>0,1,-1);material=abs(y)>=.5
                def prop(z,where):return float(z[where].mean()) if where.any() else None
                joint=cover.all(1);jointlo,jointup=boots(joint)
                metrics.append(dict(panel=pan,information=name.split('_')[0],method=name.split('_')[1],interval=typ,roots=len(y),mae=equal(e),joint95=joint.mean(),joint_lo=jointlo,joint_hi=jointup,marginal=equal(cover),width=equal(h-l),point_sign=prop(np.sign(point)==np.sign(y),material),material_n=int(material.sum()),abstain=1-call.mean(),call=call.mean(),call_accuracy=prop(sign==np.sign(y),call),material_call_accuracy=prop(sign==np.sign(y),call&material),false_null=prop(call,abs(y)<1e-8)))
            for (a,b),m in zip(permutations(range(3),2),masks):
                if m.any():cells.append(dict(panel=pan,method=name,target='STP'[a],other='STP'[b],n=int(m.sum()),mae=float(e[m].mean())))
        # Each root holds its two orientations. One-hot columns ensure the six directions have equal weight.
        def strat_diff(left,right):
            diff=v[left]-v[right];w=np.zeros_like(diff)
            for m in masks:
                if m.any():w[m]=len(diff)/(6*m.sum())
            return (diff*w).sum(1)
        for a,b in [('short_continuous','short_discrete'),('long_continuous','short_continuous'),('bms_continuous','long_continuous'),('bms_continuous','bms_ridge'),('bms_continuous','short_axis'),('short_discrete','short_ridge')]:
            val=strat_diff(a,b);lo,hi=boots(val);comparisons.append(dict(panel=pan,method=a,ref=b,delta=val.mean(),lo=lo,hi=hi))
    pd.DataFrame(metrics).to_csv(RES/'mechanism_metrics.csv',index=False)
    pd.DataFrame(cells).to_csv(RES/'mechanism_directions.csv',index=False)
    pd.DataFrame(comparisons).to_csv(RES/'mechanism_comparisons.csv',index=False)
if __name__=='__main__':
    import sys
    for s in sys.argv[1:] or ['acq','mech']:
        {'acq':acq,'mech':mech}[s]()
