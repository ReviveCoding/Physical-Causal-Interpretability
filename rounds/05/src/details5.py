import json,time
import numpy as np,pandas as pd,torch
from data5 import *
from model5 import *
from score5 import predict
from stats5 import load,PANELS
from train5 import ARMS,SEEDS
def details():
    cc=json.loads((RES/'calibrators.json').read_text()); rows=[];null=[];switch=[];ab=[]; interactions=[]; support=[]
    for law in ['nom','alt']:
        t=load(PANELS,law,'target');y=t['y'];d=y[:,1:3]-y[:,:1];ax=t['ax'];pi=t['panel'];ood=pi>=2
        for p in (1,2,3,4):
            m=pi==p;inter=y[m,3]-y[m,1]-y[m,2]+y[m,0]
            interactions.append(dict(law=law,panel=p,n=int(m.sum()),mean_abs_interaction=np.abs(inter).mean(),p90_abs_interaction=np.quantile(abs(inter),.9),share_abs_ge1=(abs(inter)>=1).mean()))
        for key,c in cc.items():
            v=load(PANELS,law,key)
            if v is None:continue
            lo=v['dlo']-c['d'];hi=v['dhi']+c['d'];margin=np.maximum(lo,-hi).min(1);sign=np.where(lo>0,1,-1)
            for p in [1,2,3,4,0]:
                m=pi==p if p else ood;rep=(margin>0)&m;error=(sign!=np.sign(d)).any(1);risk=(margin>c['threshold'])&m if c['threshold'] is not None else np.zeros(len(d),bool)
                rows.append(dict(law=law,model=key,panel=p or 'OOD',n=m.sum(),both_direction_report=rep.sum(),selective_error=error[rep].mean() if rep.any() else None,unconditional_correct_fraction=(rep&~error).sum()/m.sum(),strict_reports=risk.sum(),strict_errors=error[risk].sum(),effect_joint_coverage=((lo<=d)&(hi>=d)).all(1)[m].mean(),effect_width=(hi-lo)[m].mean(),factual_coverage=((v['flo']-c['f']<=y[:,0])&(v['fhi']+c['f']>=y[:,0]))[m].mean()))
            if not key.startswith('SharedSwap') or not key.endswith('fixed'):continue
            support.append(dict(law=law,model=key,root_count=len(d),transport_fallback=int(v['bad'].sum()),top16_mass=v['top_mass'].mean(),ess=v['ess'].mean()))
            for p in range(1,5):
                for k in range(3):
                    m=(ax==k)&(pi[:,None]==p)&(np.abs(d)<=.25)
                    null.append(dict(law=law,seed=key,panel=p,inactive_axis='STP'[k],n=m.sum(),false_ge1=(abs(v['d'][m])>=1).sum(),mae=abs(v['d'][m]-d[m]).mean() if m.any() else None))
            for pair in [(0,1),(0,2),(1,2)]:
                m=ood&(ax[:,0]==pair[0])&(ax[:,1]==pair[1])&(d.prod(1)<0)&(abs(d).min(1)>=1)
                for mode in ('d','product','map'):
                    z=v[mode][m];yy=d[m];ab.append(dict(law=law,seed=key,pair='STP'[pair[0]]+'STP'[pair[1]],method=mode,n=m.sum(),both_sign=(np.sign(z)==np.sign(yy)).all(1).mean(),signed_effect_MAE=abs(z-yy).mean(),magnitude_only_MAE=abs(abs(z)-abs(yy)).mean()))
            transition_scores={}
            for base in ('SharedEdges','ParallelSwap'):
                r=load(PANELS,law,key.replace('SharedSwap',base));fc=abs(r['f']-y[:,0])-abs(v['f']-y[:,0]);sg=(np.sign(v['d'])==np.sign(d)).all(1).astype(float)-(np.sign(r['d'])==np.sign(d)).all(1)
                transition_scores[base]=(fc,sg)
            for sl,mask in [('release',t['released']),('steady',t['steady']),('other',~(t['steady']|t['released']))]:
                m=ood&mask&(d.prod(1)<0)&(abs(d).min(1)>=1)
                for base,(fc,sg) in transition_scores.items():
                    switch.append(dict(law=law,seed=key,slice=sl,base=base,n=m.sum(),net=np.mean(((sg[m]>0)&(fc[m]>=.1)).astype(float)-((sg[m]<0)&(fc[m]<=-.1))) if m.any() else None))
    for name,v in [('uncertainty',rows),('natural_nulls',null),('inference_ablations',ab),('interaction',interactions),('support',support),('joint_by_transition',switch)]:pd.DataFrame(v).to_csv(RES/(name+'.csv'),index=False)
    match=[]
    for s in SEEDS:
        y=load(('internal',),'nom','target')['y'][:,0];a,b=[load(('internal',),'nom',f'{arm}_{s}_fixed') for arm in ('SharedSwap','SharedEdges')]
        ok=np.isfinite(np.column_stack([m['match'+str(k)] for m in (a,b) for k in (0,1)])).all(1)
        g=lambda k:abs(b['match'+k][ok]-y[ok])-abs(a['match'+k][ok]-y[ok])
        match.append(dict(seed=s,retained=int(ok.sum()),total=len(y),compatible_donor_selectivity=(g('1')-g('0')).mean() if ok.any() else None,active_mean_supported_mass=a['matchmass0'].mean(),inactive_mean_supported_mass=a['matchmass1'].mean()))
    pd.DataFrame(match).to_csv(RES/'matched_edit.csv',index=False)
def check_all():
    total=0;mx=0.;rec=[];lats=[]
    for name in PANELS:
        d=readset(name);x,_=materialize(d)
        for i in range(0,len(x),128):
            u=d['cmd'][i:i+128];n=len(u);z=np.broadcast_to(BANK,(n,*BANK.shape));base=replay(z,u)
            for k in range(3):
                hy=z.copy();hy[:,:,k]=z[:,:,k];y=replay(hy,u)[:,:,-1];mx=max(mx,float(abs(y-base[:,:,-1]).max()));total+=n*len(BANK)
            err=np.sqrt(((base[:,:,:8]-x[i:i+128,0,None,:8,1]*32)**2).mean(2)).min(1);rec.extend(err)
    assert mx<=1e-6;savej(RES/'identity_full.json',{'candidate_axis_root_checks':total,'max_A':mx,'nearest_bank_prefix_RMSE_mean_A':float(np.mean(rec))})
    d=readset('dev');x,y=materialize(d);raw=x[:,[0,3]].copy();axes=d['ax'];cmd=d['cmd']
    for arm in ARMS:
        m=loadnet(arm,17)
        for n in (1,64):
            for task in (['factual','mixed'] if not arm.startswith('Legacy') else ['factual']):
                times=[]
                for i in range(14):
                    start=time.perf_counter();v=raw[i:i+n] if task=='mixed' else raw[i:i+n,:1]
                    with torch.inference_mode():
                        l,b=prep(v) if not arm.startswith('Legacy') else (None,None);f,ss=m.states(torch.tensor(v),l,b)
                        if task=='mixed':paired(ss[-1],axes[i:i+n],cmd[i:i+n])
                    times.append((time.perf_counter()-start)*1000)
                lats.append(dict(arm=arm,batch=n,task=task,p50_ms=np.median(times[2:]),p95_ms=np.quantile(times[2:],.95),repeat=12))
    pd.DataFrame(lats).to_csv(RES/'latency.csv',index=False)
@torch.inference_mode()
def sensors():
    d=readset('final_T1');xx,y=materialize(d);ix=np.argsort(d['ids'])[:2048];q=d['q'][ix];axes=d['ax'][ix];u=d['cmd'][ix];x=xx[ix][:,[0,3]].copy();yy=y[ix];dy=yy[:,1:3]-yy[:,:1];rng=np.random.default_rng(54017);sen=q[:,[0,3],2]+rng.normal(size=(len(ix),2));bank=prep(x);records=[]
    for arm in ('SharedSwap','SharedEdges','ParallelSwap','ParallelEdges','physics256'):
        for seed in (SEEDS if arm!='physics256' else (17,)):
            model=loadnet(arm if arm!='physics256' else 'SharedSwap',seed)
            for action,ss in [('none',None),('P_sd1',sen)]:
                v=predict(model,x,axes,u,rawsensor=ss,bankdata=bank,no_tilt=arm=='physics256')
                for k in range(3):
                    m=axes==k;positive=m&(abs(dy)>=1)
                    records.append(dict(arm=arm,seed=seed,observation=action,axis='STP'[k],n=m.sum(),effect_mae=abs(v['d'][m]-dy[m]).mean(),sign_active=(np.sign(v['d'][positive])==np.sign(dy[positive])).mean(),factual_mae=abs(v['f']-yy[:,0]).mean()))
    pd.DataFrame(records).to_csv(RES/'sensor_transfer.csv',index=False)
if __name__=='__main__':
    assert (RES/'scoring_freeze.json').exists();details();check_all();sensors()
