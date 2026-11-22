import sys,joblib
import numpy as np,torch,pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from scipy.optimize import brentq
from scipy.special import softmax
from model5 import *
from data5 import *
from train5 import ARMS,SEEDS
def sensor_features(x,p):
    return np.column_stack([x[:,:,0],x[:,:8,1],p/32,(p/32)*x[:,8,0]])
def fit():
    d=readset('train');x,y=materialize(d);n=len(d['q']);z=x[:,0];rng=np.random.default_rng(51208);sen=d['q'][:,0,2]+rng.normal(size=n);models={}
    for arm in ('LegacyAllEdges','LegacyTaper'):
        for seed in SEEDS:
            m=loadnet(arm,seed)
            with torch.no_grad():p=torch.cat([m.states(t[:,None],None,None)[0] for t in torch.tensor(z).split(256)]).numpy()[:,0]
            reg=make_pipeline(StandardScaler(),Ridge(alpha=32)).fit(sensor_features(z,sen),y[:,0]-p);models[arm,seed]=reg
    joblib.dump(models,MODELS/'sensor_wrapper.joblib')
def states_at_end(z,curr):return z[:,:,0]+curr[:,:,:-1].sum(-1)*K/z[:,:,3]
def point_one(z,u):
    q=z[:,:,:3];s=q[:,:,0];t=q[:,:,1];p=q[:,:,2];c=z[:,:,3]
    from legacy_data import step
    return step(s,t,p,c,u)[1]
def witness():
    old=np.array([[.9,.80,16.,64],[.9,.70,24.,64]],float);u=np.full((2,17),32.);v=replay(old[:,None,:],u)[:,0];hy=old.copy();hy[:,2]=20;d=replay(hy[:,None,:],u)[:,0,-1]-v[:,-1]
    assert np.max(abs(v[0]-v[1]))<1e-10 and np.max(abs(d-[.800943,-.646336]))<1e-6
    base=np.array([[.887,.84,16.,64],[.887,.70,24.,64]],float);uc=np.array([[6.]*8+[32.]]*2);f=replay(base[:,None,:],uc)[:,0];assert np.max(abs(f[0,:8]-f[1,:8]))<1e-10
    return dict(old_clean_equality_A=float(np.max(abs(v[0]-v[1]))),old_P_deltas=d.tolist(),old_effect_floor_A=(d[0]-d[1])/2,release_factual=f[:,-1].tolist(),release_MAE_floor_A=(f[0,-1]-f[1,-1])/2)
def make_pair(which,condition,n):
    old=which=='legacy16';T=[.80,.70] if old else [.84,.70];P=[16.,24.]
    L=16 if old else 8;u=np.zeros((2,L+1))+32.
    if not old:u[:,:8]=6.
    if condition=='informative' and not old:u[:,-3:-1]=32
    true=np.column_stack([np.repeat(.9 if old else .887,2),T,P,np.repeat(64.,2)])
    if condition=='informative' and not old:
        for j in range(2):
            def end(s):
                z=true[j].copy();z[0]=s;cur=replay(z.reshape(1,1,4),u[j:j+1]);return states_at_end(z.reshape(1,1,4),cur)[0,0]-.9
            true[j,0]=brentq(end,.6,.90)
    truecur=replay(true[:,None,:],u)[:,0];y=truecur[:,-1];dy=[]
    for axis,val in [(2,20.),(1,.78 if old else .80)]:
        hy=true.copy();hy[:,axis]=val
        if old:delta=replay(hy[:,None,:],u)[:,0,-1]-y
        else:hy[:,0]=.9;delta=point_one(hy[:,None],32.)[:,0]-y
        dy.append(delta)
    return true,u,truecur,y,np.stack(dy,1)
@torch.inference_mode()
def evaluate():
    out=[];truth=witness();wrappers=joblib.load(MODELS/'sensor_wrapper.joblib')
    n=2048;rng=np.random.default_rng(53101);noise=rng.normal(0,.14,(n,16));independent=rng.normal(size=n)
    saved={}; oldblind=[]
    for which in ('release8','legacy16'):
        for cond in (['masked','informative','sensor'] if which=='release8' else ['masked','sensor']):
            z,u,cur,y,dy=make_pair(which,cond,n);L=u.shape[1]-1
            sensor=np.tile(z[:,2],n)+np.repeat(independent,2)
            zz=np.tile(z,(n,1));uu=np.tile(u,(n,1));target=np.tile(y,n);td=np.tile(dy,(n,1));obs=np.tile(cur[:,:-1],(n,1))+np.repeat(noise[:,:L],2,axis=0)
            obs=np.maximum(obs,0);x=np.zeros((2*n,1,9,3),np.float32);x[:,0,:,0]=uu[:,-9:]/32;x[:,0,:8,1]=obs[:,-8:]/32;x[:,0,8,2]=1
            pre=replay(np.broadcast_to(BANK,(1,*BANK.shape)),u[:1])[0];cut=BANK[:,0]+pre[:,:-1].sum(1)*K/BANK[:,3]
            delta=[]
            for ax,val in [(2,20.),(1,.78 if L==16 else .80)]:
                hy=BANK.copy();hy[:,ax]=val
                if L==16:vv=replay(hy[None],u[:1])[0,:,-1]
                else:hy[:,0]=cut;vv=point_one(hy[None],32.)[0]
                delta.append(vv-pre[:,-1])
            delta=np.stack(delta,1)
            def record(arm,seed,f,d=None,cover=None):
                fe=abs(f-target);entry=dict(anchor=which,info=cond,arm=arm,seed=seed,roots_noise=n,physical_states=2,mae=fe.mean(),pair_prediction_gap=abs(f[::2]-f[1::2]).mean())
                if d is not None:
                    succ=(np.sign(d)==np.sign(td)).all(1)
                    entry.update(both_sign=succ.mean(),effect_MAE=abs(d-td).mean(),P_sign=(np.sign(d[:,0])==np.sign(td[:,0])).mean())
                    if cover is not None:entry['raw90_joint_coverage']=cover[0].mean();entry['mean_interval_width']=cover[1].mean()
                    if arm=='SharedSwap':saved[which,cond,seed]=np.column_stack([fe,succ]).reshape(n,2,2).mean(1)
                out.append(entry)
            for arm in ARMS+('physics256',):
                for seed in (SEEDS if arm!='physics256' else (17,)):
                    net=loadnet('SharedSwap' if arm=='physics256' else arm,seed);ff=[];dd=[];coverage=[];width=[]
                    for s in range(0,len(x),256):
                        sl=slice(s,s+256);dif=np.abs((obs[sl,None,:]-pre[None,:,:-1])/.5)
                        ell=-np.where(dif<1,.5*dif**2,dif-.5).mean(-1)
                        sen=torch.as_tensor(sensor[sl,None],dtype=torch.float32) if cond=='sensor' else None
                        f,ss=net.states(torch.tensor(x[sl]),torch.tensor(ell[:,None],dtype=torch.float32),torch.tensor(np.broadcast_to(pre[:,-1],(len(ell),len(BANK))).copy(),dtype=torch.float32),sen,no_tilt=arm=='physics256')
                        fc=f[:,0].numpy()
                        if arm.startswith('Legacy') and cond=='sensor':fc=fc+wrappers[arm,seed].predict(sensor_features(x[sl,0],sensor[sl]))
                        ff.extend(fc)
                        if ss is not None:
                            weights=ss[-1][0][:,0].numpy();ix=ss[-1][1][:,0].numpy();vals=delta[ix];dd.extend((weights[:,:,None]*vals).sum(1))
                            low=np.column_stack([quant(vals[:,:,j],weights,.05) for j in range(2)]);high=np.column_stack([quant(vals[:,:,j],weights,.95) for j in range(2)])
                            coverage.extend(((td[sl]>=low-1e-6)&(td[sl]<=high+1e-6)).all(1));width.extend((high-low).mean(1))
                    record(arm,seed,np.array(ff),np.array(dd) if dd else None,(np.array(coverage),np.array(width)) if dd else None)
            logp=-.5*((obs[:,None]-cur[None,:,:-1])/.14)**2;logp=logp.sum(-1)
            if cond=='sensor':logp-=.5*(sensor[:,None]-z[None,:,2])**2
            w=softmax(logp,axis=1);record('two_state_Bayes',0,w@y,w@dy);record('true_state_oracle',0,target,td)
            truth[which+'_'+cond+'_targets']={'y':y.tolist(),'known_actions':dy.tolist()}
    # Noise pairs are paired across information conditions and models. Each replicate includes both states.
    r=np.random.default_rng(53102);ci={}
    for cond in ['informative','sensor']:
        z=np.mean([saved['release8',cond,s]-saved['release8','masked',s] for s in SEEDS],axis=0);vals=[]
        for _ in range(100):vals.extend(z[r.integers(0,n,(100,n))].mean(1))
        ci[cond]={'difference_MAE_and_both_sign':z.mean(0).tolist(),'LCB95':np.quantile(vals,.05,axis=0).tolist(),'UCB95':np.quantile(vals,.95,axis=0).tolist()}
    pd.DataFrame(out).to_csv(RES/'anchor_metrics.csv',index=False);savej(RES/'anchors.json',{'analytical':truth,'extra_information':ci})
if __name__=='__main__':
    if sys.argv[1]=='fit':fit()
    else:assert (RES/'scoring_freeze.json').exists();evaluate()
