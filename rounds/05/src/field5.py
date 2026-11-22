import sys,json,itertools
from pathlib import Path
import numpy as np,pandas as pd,torch
from data5 import *
from model5 import loadnet,prep
from train5 import SEEDS
EXT=ROOT.parent/'r5_external'; R4=EXT/'r4/Physical_Causal_Round4';results=[];contrasts=[];elig={}
def inputs(v,mask):
    u=v[:,:9].copy();h=v[:,9:].copy();med=json.loads((DATA/'imputation.json').read_text())
    for j in range(8):
        first=np.array([med.get(str(int(round(a))),med['global']) for a in u[:,0]]) if not j else h[:,j-1]
        h[:,j]=np.where(mask[:,j]&np.isfinite(h[:,j]),h[:,j],first)
    x=np.zeros((len(h),1,9,3),np.float32);x[:,0,:,0]=u/32;x[:,0,:8,1]=h/32;x[:,0,8,2]=1
    cap=np.maximum(0,np.minimum(h[:,-1],u[:,-1]));stable=np.ptp(u[:,-4:],1)<=.5;decl=stable&mask[:,-3:].all(1)&(h[:,-3]>=h[:,-2])&(h[:,-2]>=h[:,-1])&(h[:,-3]>0)
    taper=np.where(decl,np.minimum(u[:,-1],h[:,-1]*np.sqrt(h[:,-1]/np.maximum(h[:,-3],1e-5))),cap)
    return x,cap,taper
@torch.inference_mode()
def forecasts(X,mask):
    x,cap,taper=inputs(X,mask);pred={'clippedPersistence':cap,'taper':taper}; models={a+s:loadnet(a,int(s)) for a in ('SharedSwap','SharedEdges','ParallelSwap','LegacyAllEdges','LegacyTaper') for s in map(str,SEEDS)}
    gathered={k:[] for k in models}
    for start in range(0,len(x),192):
        z=x[start:start+192];l,bank=prep(z);tt=torch.as_tensor(z)
        for k,m in models.items():gathered[k].extend(m.states(tt,l,bank)[0][:,0].numpy())
    pred.update({k:np.array(v) for k,v in gathered.items()});return pred
def summary(cohort,X,mask,y,sid,device,clock,extra=None):
    pred=forecasts(X,mask); names=list(pred);base=['clippedPersistence','taper']
    if extra:
        for k,v in extra.items():pred[k]=np.asarray(v);base.append(k)
    units=pd.DataFrame(dict(sid=sid,device=device,time=clock));units['week']=(np.array(clock)//604800).astype('i8')
    er=pd.DataFrame({k:v-y for k,v in pred.items()}); frame=pd.concat([units,er.abs()],axis=1)
    for slice_name,take in [('all',np.ones(len(y),bool)),('up',X[:,8]-X[:,7]>=2),('down',X[:,8]-X[:,7]<=-2),('steady',abs(X[:,8]-X[:,7])<2)]:
        if not np.any(take):continue
        sf=frame.loc[take];metrics=sf.groupby('sid')[list(er)].mean().mean();signed=pd.concat([units,er],axis=1).loc[take].groupby('sid')[list(er)].mean().mean()
        for method in list(pred):
            results.append(dict(cohort=cohort,slice=slice_name,arm=method,n_sessions=sf.sid.nunique(),n_devices=sf.device.nunique(),n_windows=len(sf),session_MAE=metrics[method],window_MAE=er.loc[take,method].abs().mean(),bias=signed[method]))
        for arm in ('SharedSwap','SharedEdges','ParallelSwap','LegacyAllEdges','LegacyTaper'):
            cols=[arm+str(s) for s in SEEDS];results.append(dict(cohort=cohort,slice=slice_name,arm=arm,n_sessions=sf.sid.nunique(),n_devices=sf.device.nunique(),n_windows=len(sf),session_MAE=metrics[cols].mean(),window_MAE=er.loc[take,cols].abs().mean().mean(),bias=signed[cols].mean()))
    dd=pd.DataFrame({'sid':sid,'device':device,'week':units.week,'candidate':er[[f'SharedSwap{s}' for s in SEEDS]].abs().mean(1),**{b:er[b].abs() for b in base}})
    means=dd.groupby('sid').agg({'device':'first','week':'first','candidate':'mean',**{b:'mean' for b in base}});rng=np.random.default_rng(51027)
    for group in ['session','charger','week']:
        labs=np.arange(len(means)) if group=='session' else means['device' if group=='charger' else 'week'].to_numpy()
        uu,idx,count=np.unique(labs,return_inverse=True,return_counts=True); vals=np.column_stack([np.bincount(idx,weights=means.candidate-means[b],minlength=len(uu)) for b in base]);bb=[]
        for _ in range(100):
            draws=rng.integers(0,len(uu),(100,len(uu)));bb.extend(vals[draws].sum(1)/count[draws].sum(1)[:,None])
        bb=np.array(bb)
        for j,k in enumerate(base):contrasts.append(dict(cohort=cohort,cluster=group,baseline=k,groups=len(uu),delta=vals[:,j].sum()/count.sum(),lo=np.quantile(bb[:,j],.025),hi=np.quantile(bb[:,j],.975),ucb=np.quantile(bb[:,j],.95)))
    np.savez_compressed(RES/('field_predictions_'+cohort+'.npz'),session=sid,device=device,time=clock,y=y,**pred)
def uk():
    with np.load(R4/'data/uk_arrival.npz') as z:
        allids=z['meta_sid'];alldev=z['meta_dev'];old_ids=set();old_dev=set()
        for sub in ['r2','r3']:
            for p in (EXT/sub).rglob('*.npz'):
                if not any(k in p.name for k in ['uk','crowdcharge']):continue
                with np.load(p,allow_pickle=False) as q:
                    if 'meta_dev' in q:old_dev.update(q['meta_dev'].tolist())
                    if 'meta_sid' in q:old_ids.update(q['meta_sid'].tolist())
        allrows=pd.read_csv(R4/'results/uk_rows_arrival.csv.gz');old_dev.update(allrows.device.unique());old_ids.update(allrows.session.unique())
        for fname in ('uk_rows_scheduled.csv.gz','uk_rows_delay120.csv.gz','uk_rows_scheduled30.csv.gz'):
            known=pd.read_csv(R4/'results'/fname,usecols=['session','device']);old_ids.update(known.session.unique());old_dev.update(known.device.unique())
        fresh=(~np.isin(allids,list(old_ids)))&(~np.isin(alldev,list(old_dev)))
        elig['UK']={'published_issued_timestamp':False,'historical_sessions_in_candidate_archive':len(allids),'fresh_charger_and_session_in_archive':int(fresh.sum()),'cache_unseen_sessions':int((~np.isin(allids,list(old_ids))).sum()),'separate_publication':'Archive has observed back-office and device allocations at the same timestamp, no issuance timestamp. Raw permanent provider link returned HTTP 403 here. Archive availability is not a census of all UK transactions.'}
        # Historical held sessions with already published R4 predictions, matched by exact session and cutoff.
        raw=allrows[allrows.panel=='held'].set_index(['session','time']);idx=z['sid'];s=allids[idx];t=z['time'];i0=pd.MultiIndex.from_arrays([s,t]);use=raw.index.get_indexer(i0);keep=use>=0;ref=raw.iloc[use[keep]]
        np.testing.assert_allclose(ref.y,z['Y'][keep],atol=1e-5)
        summary('UK_held_replay',z['X'][keep],z['mask'][keep],z['Y'][keep],s[keep],alldev[idx[keep]],t[keep],{'R4frozen':ref.frozen.to_numpy(),'R4selected':ref.selected.to_numpy()})
        if fresh.any():
            order=np.where(fresh)[0];order=order[np.argsort(z['meta_start'][order])];order=order[-int(np.ceil(.2*len(order))):];use=np.isin(idx,order)
            summary('UK_cached_new_observed',z['X'][use],z['mask'][use],z['Y'][use],s[use],alldev[idx[use]],t[use])
def kit():
    tables=pd.read_csv(R4/'data/kit_seconds.csv.gz');record=pd.read_csv(R4/'data/kit_recordings.csv');dt=tables.merge(record,on='charging_uuid')
    rows=[]; counts={}
    for sid,g in dt.groupby('charging_uuid'):
        g=g.sort_values('utc');t=g.utc.to_numpy();s=g.setpoint.to_numpy();c=g.current.to_numpy();model=g.car_brand.iloc[0]+' '+g.car_model.iloc[0]
        for k in np.flatnonzero(abs(np.diff(s))>=2)+1:
            cut=t[k];edges=cut+np.arange(-8,2)*300
            if edges[0]<t[0] or edges[-1]>t[-1]+1:continue
            ix=np.searchsorted(t,edges);hs=[];hp=[];valid=True
            for l in range(9):
                v=c[ix[l]:ix[l+1]];u=s[ix[l]:ix[l+1]]
                gu=np.isfinite(u)&(u>=0)&(u<=128);gv=np.isfinite(v)&(v>=0)&(v<=128)
                if gv.sum()<240 or (l<8 and gu.sum()<240):valid=False;break
                hs.append(v[gv].mean());hp.append(u[gu].mean() if gu.any() else np.nan)
            if valid:rows.append((sid,model,cut,s[k],s[k-1],np.r_[hp[:8],s[k],hs[:8]],hs[-1]))
    if rows:
        ss,model,t,new,old,x,y=zip(*rows);x=np.array(x);y=np.array(y);ss=np.array(ss);model=np.array(model);t=np.array(t)
        for typ,m in [('up',np.array(new)>np.array(old)),('down',np.array(new)<np.array(old))]:
            if m.any():summary('KIT_step_'+typ,x[m],np.ones((m.sum(),8),bool),y[m],ss[m],model[m],t[m],{'setpoint':np.array(new)[m]})
    bench=json.loads((R4/'results/kit_additional_baselines.json').read_text())
    elig['KIT']={'historical_recordings':len(record),'models':(record.car_brand+' '+record.car_model).nunique(),'five_minute_step_windows':len(rows),'historical_30second_benchmark':bench,'status':'known setpoint-response replay, grouped by vehicle model'}
def us():
    with (RES/'acn_acquisition.json').open() as f:ac=json.load(f)
    assert ac['checked_prior_session_ids']>0
    for s in ['caltech','jpl','office_01']:
        p=DATA/('acn_'+s+'.npz')
        if not p.exists():elig[s]={'eligible_sessions':0,'status':'no unused eligible session'};continue
        with np.load(p) as z:
            idx=z['sid'];sids=z['meta_sid'][idx];dev=z['meta_dev'][idx]
            eligibility=ac['sites'][s];elig[s]={**eligibility,'issued_time':False,'schema':'latest observed pilot at or before cutoff','enough_for_secondary_inference':len(z['meta_sid'])>=100 and len(set(dev))>=10}
            summary(s+'_fresh_observed',z['X'],z['mask'],z['Y'],sids,dev,z['time'])
def main():
    assert (RES/'scoring_freeze.json').exists();us();uk();kit()
    pd.DataFrame(results).to_csv(RES/'field_metrics.csv',index=False);pd.DataFrame(contrasts).to_csv(RES/'field_intervals.csv',index=False);savej(RES/'field_eligibility.json',elig)
if __name__=='__main__':main()
