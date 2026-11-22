"""Independent checks of the decision ledger and predeclared comparative sensitivities."""
from pathlib import Path
import sys,json
import numpy as np,pandas as pd
from data5 import *
from stats5 import PANELS,load,stack,bags,Family,SEEDS
from model5 import BANK
def audit():
    rows=[];emp=[];exposure={};field=[]
    line=json.loads((RES/'lineage.json').read_text());catalog=np.load(DATA/'prior40_catalog.npz');first=np.load(DATA/'first_attempt_signatures.npz')
    seen=set(catalog['signature'])|set(first['signature']);total=set();byrole={}
    for key in ('init','train','dev','cal',*PANELS):
        d=readset(key);ss=set(d['signature']);overlap=len(ss&seen);within=len(d['signature'])-len(ss);between=len(total&ss);assert overlap==within==between==0
        total|=ss;byrole[key]={'roots':len(ss),'overlap_historical_or_first_attempt':overlap,'within':within,'across_round5_splits':between}
    for law in ('nom','alt'):
        y=load(PANELS,law,'target');true=y['y'][:,1:3]-y['y'][:,:1];pi=y['panel'];ax=y['ax'];axis=ax[:,0]*3+ax[:,1]
        op=(pi>=2)&(np.abs(true).min(1)>=1)&(true.prod(1)<0);groups=[op&(axis==k) for k in np.unique(axis)]
        a=stack(PANELS,law,'SharedSwap','fixed');f=Family(bags(y,PANELS));mae=lambda ff:abs(ff-y['y'][:,:1])
        for arm in ('physics256','inverse1096','inverse4096'):
            c=stack(PANELS,law,arm,'fixed');f.add('factual_gain_vs_'+arm,mae(c['f'])-mae(a['f']),[pi==k for k in (2,3,4)],0)
        for mode in ('product','map'):
            ss=lambda d:(np.sign(d)==np.sign(true[:,None])).all(2).astype('f')
            f.add('both_sign_gain_vs_'+mode,ss(a['d'])-ss(a[mode]),groups,0)
            f.add('effect_MAE_gain_vs_'+mode,(abs(a[mode]-true[:,None])-abs(a['d']-true[:,None])).mean(2),groups,0)
        for v in f.finish():rows.append({'law':law,**v,'interpretation':'descriptive paired estimates; ingredient claim additionally bounded by fallback rate'})
        for pi0 in range(1,5):
            subset=pi==pi0
            for k in range(3):
                mm=(ax==k)&subset[:,None]& (abs(true)>=1)
                errs=(abs(a['d']-true[:,None])).mean(1)
                emp.append(dict(law=law,panel=pi0,axis='STP'[k],active_n=mm.sum(),average_signed_effect_MAE=errs[mm].mean() if mm.any() else None))
    for p in RES.glob('field_predictions_*.npz'):
        cohort=p.stem.removeprefix('field_predictions_')
        with np.load(p) as z:
            est=np.mean([abs(z['SharedSwap'+str(s)]-z['y']) for s in SEEDS],axis=0)
            for baseline in ('LegacyAllEdges','SharedEdges','ParallelSwap'):
                gap=np.mean([abs(z[baseline+str(s)]-z['y']) for s in SEEDS],axis=0)-est
                df=pd.DataFrame(dict(s=z['session'],dev=z['device'],gap=gap));m=df.groupby('s').agg({'dev':'first','gap':'mean'})
                units,ix,c=np.unique(m.dev,return_inverse=True,return_counts=True);g=np.bincount(ix,weights=m.gap);rng=np.random.default_rng(51027);bb=[]
                for _ in range(100):
                    ids=rng.integers(0,len(c),(100,len(c)));bb.extend(g[ids].sum(1)/c[ids].sum(1))
                field.append(dict(cohort=cohort,reference=baseline,session_MAE_gain_A=m.gap.mean(),charger_lcb=np.quantile(bb,.025),charger_ucb=np.quantile(bb,.975)))
    # The paired-observation diagnostic has no registered factual head. Raw helper held an inverse proxy in that column.
    m=pd.read_csv(RES/'metrics.csv');m.loc[m.arm=='pairedObservation','mae']=np.nan;m.to_csv(RES/'metrics_scoped.csv',index=False)
    # Compare the structurally assigned field means and sample counts against a fresh reading of per-row predictions.
    df=pd.read_csv(RES/'field_metrics.csv')
    for p in RES.glob('field_predictions_*.npz'):
        k=p.stem.removeprefix('field_predictions_');line0=df[(df.cohort==k)&(df.arm=='SharedSwap')&(df['slice']=='all')].iloc[0]
        with np.load(p) as d:
            e=np.stack([abs(d['SharedSwap'+str(s)]-d['y']) for s in SEEDS]).mean(0)
            v=pd.Series(e).groupby(d['session']).mean().mean()
            assert abs(v-line0.session_MAE)<2e-5 and len(e)==line0.n_windows
    dec=json.loads((RES/'decisions.json').read_text()); tab=m[m.budget.eq('fixed')&m.panel.eq('OOD')&m.law.eq('nom')].groupby('arm').mae.mean()
    for base in ('LegacyAllEdges','LegacyTaper','ParallelSwap','SharedEdges'):
        x=next(z for z in dec['fixed']['tests'] if z['test']=='F_OOD_'+base)
        assert abs(x['value']-(tab[base]-tab['SharedSwap']))<2e-5
    for law in ('nom','alt'):
        for r in PANELS:
            d=load((r,),law,'target');assert len(d['ids'])==3456 and len(set(d['ids']))==3456
            for a in ('SharedSwap','SharedEdges','ParallelSwap','ParallelEdges','LegacyTaper','LegacyAllEdges'):
                for s in SEEDS:
                    p=load((r,),law,f'{a}_{s}_fixed');assert np.isfinite(p['f']).all()
                    if 'd' in p:assert np.isfinite(p['d']).all()
    savej(RES/'verification.json',dict(reverified_splits=byrole,n_historical=len(catalog['signature']),n_previous_release=len(first['signature']),all_finite=True,field_reaggregated=True,forecasts_reaggregated=True))
    savej(RES/'physical_and_transport_comparisons.json',rows);pd.DataFrame(emp).to_csv(RES/'active_effect_by_axis.csv',index=False);pd.DataFrame(field).to_csv(RES/'field_vs_learned.csv',index=False)
if __name__=='__main__':audit()
