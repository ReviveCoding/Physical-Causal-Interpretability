import time,copy,json,joblib
from pathlib import Path
import numpy as np,torch
from scipy.special import softmax
from data import *
from models import *
from fit import risk

def donor_rescue(d,b):
    # Siblings have the same chosen mechanism, different nuisance, independent measurement noise.
    model,U=b['model'],b['U'];seed=b['seed'];N=len(d['ids'])
    base=encode(model,d['x'][:,0]);y0=read(model,base);baseerr=np.abs(y0-d['y'][:,0]);res={}
    for k in (0,1):
        keep=d['y'][:,0];sx=[];dist=[]
        for j in range(3):
            rr=rng('rescue',d['ids'][0],k,j)
            raw={name:d[name] for name in ('ids','q','cap','cmd','noise','mask','ax','sub','panel')}
            raw={**raw,'q':np.repeat(d['q'][:,2-k:3-k],4,axis=1),'noise':rr.normal(0,.14,(N,8)),'mask':np.ones((N,8),bool)}
            donor=realize(raw,True)['x'][:,0];sx.append(donor);dist.append(np.sum(((donor[:,:8,1]-d['x'][:,0,:8,1])*d['mask'])**2,1))
        chosen=np.stack(sx,1)[np.arange(N),np.argmin(dist,axis=0)]
        v=encode(model,chosen)-base;target=d['ax'][:,k];wrong=d['ax'][:,1-k];norm=np.linalg.norm(proj(v,U[target]),axis=1)
        rr=rng('rescue_random',seed,k);rv=rr.normal(size=v.shape);rv=(rv*norm[:,None]/np.maximum(np.linalg.norm(rv,axis=1)[:,None],1e-12)).astype(np.float32)
        for name,vec in [('target',proj(v,U[target])),('wrong',proj(v,U[wrong])),('norm',rv),('full',v)]:
            res['rescue_'+name+str(k)]=np.abs(read(model,base+vec)-keep)
    res['rescue_base']=baseerr
    return res
def diagnose(d,b,full=False):
    model,U=b['model'],b['U'];seed=b['seed']
    pred=outputs(model,d,U,b['short'],b['shared'],seed,others=b['others'] if full else None)
    i,k,m,w=axisrows(d);N=len(d['ids']);ref=d['y'][i,w]-d['y'][i,0];nref=d['y'][i,2-k]-d['y'][i,0]
    key=d['_ident'][i,m]
    binding=(np.abs(ref)>=.50)&((d['slack'][i,0]<=1e-5)|(d['slack'][i,w]<=1e-5))
    nonbinding=(np.abs(ref)<=.05)&(d['slack'][i,0]>1e-5)&(d['slack'][i,w]>1e-5)
    pred.update(ref=ref.reshape(N,2),active=binding.reshape(N,2),nonbinding=nonbinding.reshape(N,2),ident=key.reshape(N,2),cross=((key==2)&binding&(np.abs(nref)>.05)).reshape(N,2),intxn=d['y'][:,3]-d['y'][:,1]-d['y'][:,2]+d['y'][:,0],y=d['y'],ax=d['ax'],sub=d['sub'],ids=d['ids'])
    if full:
        h=encode(model,d['x']);b0=h[i,0];pd=proj(h[i,3]-b0,U[m])
        pred['distance_mixed']=b['knn'].kneighbors(b0+pd)[0].reshape(N,2)
        pred['norm_mixed']=np.linalg.norm(pd,axis=1).reshape(N,2)
        pred['off_support']=pred['distance_mixed']>b['offthr']
        pred['probe']=b['probe'].predict(h[:,0]);pred['probe_shuffle']=b['probe_null'].predict(h[:,0]);pred['true_q']=d['q'][:,0]
        pred['forecast_base']=read(model,h[:,0]);pred['forecast_erm']=forecast(b['erm'],d['x'][:,0])
        # Factual necessity: same nuisance, incompatible target component versus matched-size scrambling.
        shuffle=rng('factual_resample',d['ids'][0],seed).permutation(N)
        v=proj(h[shuffle,0]-h[:,0],U[d['ax'][:,0]])
        rv=rng('factual_norm',d['ids'][0],seed).normal(size=v.shape).astype('f')
        rv=rv*np.linalg.norm(v,axis=1)[:,None]/np.maximum(np.linalg.norm(rv,axis=1)[:,None],1e-12)
        pred['necessity']=read(model,h[:,0]+v);pred['necessity_norm']=read(model,h[:,0]+rv)
        if d['panel']=='T4':pred.update(donor_rescue(d,b))
    return pred

def correction(d,b,full=False):
    model=b['model'];x=d['x'][:,0];h=encode(model,x);f=read(model,h)
    z=basic(d,model,h);xx=np.column_stack([z,extra(h,b['U'],b['center'],b['probe'])])
    pred={arm:forecast(m,x) for arm,m in b['repairs'].items()}
    pred.update(base=f,y=d['y'][:,0],sub=d['sub'],ids=d['ids'],p=d['cmd'][:,-1])
    if full:
        pred['risk_observable']=risk(b['tri'][0],z);pred['risk_internal']=risk(b['tri'][1],xx)
        pred['risk_random']=rng('triage',b['seed'],d['ids'][0]).random(len(h))
        prob=softmax(b['cause'].decision_function(xx)/b['temp'],axis=1);pred['cause_pred']=b['cause'].classes_[prob.argmax(1)]
        pred['insufficient']=(prob.max(1)<.70)|(d['mask'].sum(1)<4);pred['cause_true']=sensitivity(d) if 'q' in d else np.full(len(h),-1)
        pred['unsupported']=(x[:,:,0].min(1)<.25)|(x[:,:,0].max(1)>1.000001)|(x[:,0:8,1].max(1)>1.15)
        if 'q' in d:
            w=d['ax'][:,0];ref=d['y'][:,1]-d['y'][:,0]
            cmd6=np.array([rng('future_schedule',z).choice([8.,16.,24.,32.],5,p=[.08,.20,.32,.4]) for z in d['ids']])
            long_cmd=np.column_stack([d['cmd'],cmd6]);future,_=simulate(d['q'][:,0],d['cap'],long_cmd)
            pred['future_energy']=future[:,8:].sum(1)*K
            for arm,m in b['repairs'].items():
                ha=encode(m,d['x'][:,:2]);v=ha[:,1]-ha[:,0]
                for nm,u in [('old',b['U']),('refit',b['refitted'][arm])]:
                    pred[arm+'_'+nm+'_effecterr']=np.abs(read(m,ha[:,0]+proj(v,u[w]))-read(m,ha[:,0])-ref)
                window=x.copy();est=np.zeros(len(window))
                for j in range(6):
                    pp=pred[arm] if j==0 else forecast(m,window)
                    est+=pp*K
                    if j<5:
                        window[:,:8,0]=window[:,1:,0].copy();window[:,:7,1]=window[:,1:8,1].copy();window[:,7,1]=pp/32
                        window[:,8,0]=cmd6[:,j]/32
                pred[arm+'_30min_energy']=est
        if 'cost_models' in b:
            for arm,m in b['cost_models'].items():
                if m is not None:pred['cost_'+arm]=forecast(m,x)
    return pred
def cost_models(b):
    # Scoring time reserved equally; tune neither cost nor step count on final outcomes.
    mods={};steps={};seed=b['seed'];log=b['timings']
    for a in (*LOSSES,*SELECT):
        ref='S_ERROR' if a in SELECT else 'R_CONTINUE_TAPER4D'
        cap=float(np.median(log[ref]['reference_dev_repeats_s']))
        allowed=[n for n,t in log[a]['trace'] if t+log[a]['overhead_s']<=cap]
        n=max(allowed,default=0);steps[a]=dict(step=n,training_and_preprocessing_cap_s=cap)
        if not n:mods[a]=None;continue
        m=copy.deepcopy(b['model'])
        sd=torch.load(ROOT/'models'/('main_'+str(seed)+'_'+a+'.pt'),map_location='cpu',weights_only=True)
        m.load_state_dict(sd[n]);mods[a]=m.eval()
    b['cost_models']=mods
    return steps

