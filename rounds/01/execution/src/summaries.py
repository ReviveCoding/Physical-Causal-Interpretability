from pathlib import Path
import json,math,itertools,collections
import numpy as np,pandas as pd
from sklearn.metrics import average_precision_score,brier_score_loss,f1_score
from data import ROOT,OUT,write_json,digest,K
from analysis import np as numpy_module
SEEDS=(17,43,97)
LOSSES=("R_GENERIC","R_AUGMENT","R_CONTINUE_TAPER4D","R_PHYSICS","R_PAIRED_ALL","R_MULTI_MECH")
SELECT=("S_RANDOM","S_ERROR","S_OBSERVABLE","S_DIAGNOSTIC")
NAMES=('S','T','P')
PRED=OUT/'predictions'
def bootmean(a,groups=None,B=10000):
    a=np.asarray(a); a=a[:,None] if a.ndim==1 else a
    if groups is None:groups=np.zeros(len(a),int)
    rng=np.random.default_rng(20261121);bs=np.zeros((B,a.shape[1]));norm=0
    for g in np.unique(groups):
        aa=a[groups==g];n=len(aa);norm+=1
        for start in range(0,B,80):
            m=min(80,B-start);idx=rng.integers(0,n,(m,n));w=np.asarray([np.bincount(j,minlength=n) for j in idx],dtype=np.float64)
            bs[start:start+m]+=w@aa/n
    bs/=norm;return np.percentile(bs,[2.5,97.5],axis=0).T
def member(site,seed,field=False,kind='ordinary',diagnostic=False):
    n=f'field_{site}_{seed}.npz' if field else f'{"diagnosis" if diagnostic else "repair"}_{site}_{kind}_{seed}.npz'
    return np.load(PRED/n)
def foldavg(values,ids):
    unique,inv=np.unique(ids,return_inverse=True);w=np.bincount(inv)
    return np.column_stack([np.bincount(inv,weights=a)/w for a in values]),unique
def diag():
    rows=[];sanity=[];sup=[]
    for p in ('T1','T2','T3','T4'):
        for seed in SEEDS:
            with member(p,seed,diagnostic=True) as z:
                ref=z['ref'];assign=z['ax'];N=len(assign)
                masks={'all':np.ones_like(ref,bool),'identifiable_active':(z['ident']==2)&z['active'],'mixed_identifiable':z['cross'],'nonbinding':z['nonbinding'],'unidentifiable':z['ident']==0}
                methods=[k for k in z.files if k.endswith('_single') or k.endswith('_mixed') if k not in ('distance_mixed','off_support','norm_mixed')]
                for case,mask in masks.items():
                    for axis in [-1,0,1,2]:
                        hit=mask if axis<0 else mask&(assign==axis)
                        if not hit.any():continue
                        count=int(hit.any(1).sum())
                        for method in methods:
                            a=z[method]
                            e=a if method.startswith(('randerr_','normerr_')) else np.abs(a-ref)
                            d=np.divide((e*hit).sum(1),hit.sum(1),out=np.zeros(N),where=hit.sum(1)>0)
                            rows.append(dict(panel=p,seed=seed,subset=case,axis='all' if axis<0 else NAMES[axis],method=method,n_roots=count,MAE_A=d[hit.any(1)].mean()))
                m=z['ident']==2
                for axis in range(3):
                    ix=assign==axis
                    sup.append(dict(panel=p,seed=seed,axis=NAMES[axis],assigned=int(ix.sum()),identifiable=int((m&ix).sum()),binding_identifiable=int((m&ix&z['active']).sum()),cross=int((ix&z['cross']).sum()),probe_MAE=float(np.abs(z['probe'][:,axis]-z['true_q'][:,axis]).mean()),shuffle_probe_MAE=float(np.abs(z['probe_shuffle'][:,axis]-z['true_q'][:,axis]).mean()),units='A' if axis==2 else 'SOC fraction'))
                c={'panel':p,'seed':seed,'kind':'ordinary','max_same_donor_sanity_A':float(np.max(np.abs(z['scale0.0_single']))),'mean_abs_interaction_A':float(np.abs(z['intxn']).mean()),'off_support_fraction':float(z['off_support'].mean()),'mean_norm_mixed':float(z['norm_mixed'].mean()),'natural_nonbinding_abs_swap_A':float(np.mean(np.abs(z['swap_single'][z['nonbinding']]))) if z['nonbinding'].any() else None,'nuisance_only_mean_abs_A':float(np.abs(z['nuisance_only']).mean()),'factual_MAE_A':float(np.abs(z['forecast_base']-z['y'][:,0]).mean()),'factual_necessity_MAE_A':float(np.abs(z['necessity']-z['y'][:,0]).mean()),'factual_norm_MAE_A':float(np.abs(z['necessity_norm']-z['y'][:,0]).mean())}
                if p=='T4':
                    severe=z['rescue_base']>=2;c['rescue_n']=int(severe.sum());c['rescue_original_MAE_A']=float(z['rescue_base'][severe].mean())
                    for method in ('target','wrong','norm','full'):
                        c['rescue_'+method+'_MAE_A']=float(np.mean([z[f'rescue_{method}{k}'][severe].mean() for k in (0,1)]))
                sanity.append(c)
            for kind in ('identity','low'):
                with member(p,seed,kind=kind,diagnostic=True) as z:
                    sanity.append(dict(panel=p,seed=seed,kind=kind,n=len(z['ids']),max_abs_target_A=float(np.max(np.abs(z['ref']))),max_abs_swap_A=float(np.max(np.abs(z['swap_single']))),mean_abs_swap_A=float(np.abs(z['swap_single']).mean())))
    pd.DataFrame(rows).to_csv(OUT/'diagnostic_slices.csv',index=False)
    pd.DataFrame(sup).to_csv(OUT/'identifiability.csv',index=False)
    pd.DataFrame(sanity).to_csv(OUT/'diagnostic_controls.csv',index=False)
def recallvals(y,score,ids):
    n=len(y);k=math.ceil(.2*n);tie=np.array([digest('triage_tie',v) for v in ids]);order=np.lexsort((tie,-score));hits=int(y[order[:k]].sum());base=float(y.mean())
    return dict(reviewed=k,hits=hits,events=int(y.sum()),precision20=hits/k,recall20=hits/y.sum() if y.sum() else np.nan,auprc=average_precision_score(y,score) if y.sum() else np.nan,brier=brier_score_loss(y,score),prevalence=base)
def rankboot(y,scores,ids,seed=20261121):
    n=len(y);k=math.ceil(.2*n);B=10000;rr=np.random.default_rng(seed);out=np.empty(B)
    tie=np.array([digest('triage_tie',v) for v in ids]);orders=[np.lexsort((tie,-s)) for s in scores]
    for start in range(0,B,64):
        m=min(64,B-start);idx=rr.integers(0,n,(m,n));w=np.asarray([np.bincount(row,minlength=n) for row in idx])
        a=[]
        for ix in orders:
            ww=w[:,ix];used=np.minimum(ww,np.maximum(0,k-(ww.cumsum(1)-ww)))
            a.append((used@y[ix])/k)
        out[start:start+m]=a[0]-a[1]
    return out
def forecast_summary():
    fr=[];tri=[];ci=[];cause=[];detail=[];field_rank={}
    sites=['T1','T2','T3','T4','caltech','jpl','office_01']
    for site in sites:
        field=not site.startswith('T');byseed=[];ranks=[]
        for seed in SEEDS:
            with member(site,seed,field) as z:
                ids=z['ids'];y=z['y'];N=len(ids);unique=np.unique(ids);split=z['sub'];p=z['p'];hests={r:z[r] for r in ['base',*LOSSES,*SELECT]+(['persistence'] if field else [])+[k for k in z.files if k.startswith('cost_')]}
                ma={};viol={}
                for name,pr in hests.items():
                    vals=np.stack([np.abs(pr-y),pr-y,np.abs(pr-y)>2,(pr < -1e-5)|(pr>p+1e-5),np.abs(np.clip(pr,0,p)-y)],axis=1)
                    v,keys=foldavg(vals.T,ids);ma[name]=v[:,0];viol[name]=v[:,3]
                    if field or site not in ('T3','T4'):summ=v.mean(0)
                    else:summ=np.mean([vals[split==c].mean(0) for c in (0,1,2)],axis=0)
                    energy=float(np.abs(z[name+'_30min_energy']-z['future_energy']).mean()) if name+'_30min_energy' in z.files else None
                    fr.append(dict(panel=site,seed=seed,method=name,n_roots=len(keys),windows=N,mae_A=summ[0],bias_A=summ[1],abs_error_gt2_rate=summ[2],raw_violation_rate=summ[3],clipped_mae_A=summ[4],energy_5min_kWh=(summ[0]*K if not field else None),energy_30min_kWh=energy))
                    if name in LOSSES+SELECT and not field:
                        detail.append(dict(panel=site,seed=seed,method=name,frozen_U_A=float(z[name+'_old_effecterr'].mean()),refitted_U_A=float(z[name+'_refit_effecterr'].mean())))
                # Preserve root ordering used by foldavg for bootstrap differences.
                us,first=np.unique(ids,return_index=True)
                ds=[];pairs=[('R_MULTI_MECH','R_CONTINUE_TAPER4D'),('R_MULTI_MECH','R_PAIRED_ALL'),('S_DIAGNOSTIC','S_OBSERVABLE')]
                if field:pairs.append(('R_MULTI_MECH','persistence'))
                for a,b in pairs:ds.extend([ma[a]-ma[b],viol[a]-viol[b]])
                weeks=(z['time'][first]//604800).astype(int) if field else np.zeros(len(first),int)
                byseed.append(np.column_stack(ds))
                # Operational review unit is the earliest eligible cutoff per source session; also publish all-window scores.
                idx=first if field else np.arange(N)
                event=(np.abs(z['base'][idx]-y[idx])>=2).astype(int)
                for name in ('risk_random','risk_observable','risk_internal'):
                    met=recallvals(event,z[name][idx],ids[idx]);tri.append(dict(panel=site,seed=seed,method=name,n=len(idx),**met))
                if field:ranks.append(rankboot(event,[z['risk_internal'][idx],z['risk_observable'][idx]],ids[idx]))
                abst=z['insufficient'][idx]|z['unsupported'][idx];ok=~abst
                row=dict(panel=site,seed=seed,abstention=float(abst.mean()),coverage=float(ok.mean()),accepted_failure_rate=float(event[ok].mean()) if ok.any() else None)
                if not field:
                    row['cause_macroF1_all']=float(f1_score(z['cause_true'][idx],z['cause_pred'][idx],average='macro',zero_division=0))
                    # Join oracle-identifiability for repair source roots separately from diagnostics; filled by the supporting evaluation.
                cause.append(row)
        A=np.mean(byseed,axis=0);groups=None if field or site not in ('T3','T4') else split[first];interval=bootmean(A,groups)
        for k,(a,b) in enumerate(pairs):
            for j,metric in enumerate(('mae_A','raw_violation_rate')):
                ix=2*k+j;col=A[:,ix];row={'panel':site,'candidate':a,'baseline':b,'metric':metric,'delta':float(col.mean()) if groups is None else float(np.mean([col[groups==g].mean() for g in np.unique(groups)])),'lo95':interval[ix,0],'hi95':interval[ix,1]}
                if field:
                    # Resample calendar-week clusters with their sessions, keeping each original session equally weighted in estimate.
                    wk,inv=np.unique(weeks,return_inverse=True);counts=np.bincount(inv);sums=np.bincount(inv,weights=col);r=np.random.default_rng(20261121);ii=r.integers(0,len(wk),(10000,len(wk)));bs=sums[ii].sum(1)/counts[ii].sum(1);row.update(weeks=len(wk),week_lo=float(np.quantile(bs,.025)),week_hi=float(np.quantile(bs,.975)))
                ci.append(row)
        if field:field_rank[site]=np.percentile(np.mean(ranks,axis=0),[2.5,97.5]).tolist()
    for name,ob in [('forecast_metrics',fr),('triage_metrics',tri),('transfer_intervals',ci),('triage_abstention',cause),('postrepair_alignment',detail)]:
        pd.DataFrame(ob).to_csv(OUT/(name+'.csv'),index=False)
    write_json(OUT/'field_triage_precision_delta_ci.json',field_rank)
if __name__=='__main__':diag();forecast_summary()

