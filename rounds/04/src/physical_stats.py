from scipy.stats import beta
from pci4io import *
from physical4 import ACTIONS
PHYS=('coarse','dense','uniform','adaptive','robust','adaptive_robust')
POL=('none',*ACTIONS,'parameter','sign_information','pairs_legacy','pairs_wide','pairs_cost2')
def load_samples(role):
    parts=[];panel=[]
    for name in PANELS:
        z=dict(np.load(RES/f'physics_{role}_{name}.npz'))
        parts.append(z);panel.extend([name]*len(z['ids']))
    keys=['ids','truth','axis','actions','scores','priority','times']+['phys_'+k for k in ('coarse','uniform','dense','robust','dense_robust')]+['obs_'+k for k in ('none',*ACTIONS)]
    d={k:np.concatenate([z[k] for z in parts]) for k in keys};d['panel']=np.array(panel)
    order=np.argsort([sha('router_batch|'+v) for v in d['ids']]);route=np.zeros(len(order),bool)
    for off in range(0,len(order),48):
        ids=order[off:off+48];route[ids[np.argsort(-d['priority'][ids],kind='stable')[:len(ids)//2]]]=True
    for name,coarse,dense in [('adaptive','coarse','dense'),('adaptive_robust','robust','dense_robust')]:
        d['phys_'+name]=np.where(route[:,None,None],d['phys_'+dense],d['phys_'+coarse])
    d['routed']=route
    all_obs=np.stack([d['obs_'+k] for k in ACTIONS],1);i=np.arange(len(route))
    for j,k in enumerate(POL[-5:]):d['obs_'+k]=all_obs[i,d['actions'][:,j]]
    return d
def sign(v):return np.where(abs(v)<1e-8,0,np.sign(v))
def confidence(a):return abs(a[:,:,0])/(.1+(a[:,:,2]-a[:,:,1])/2)
def high_risk(calls,errors,seed=741):
    a=errors.sum(1);b=calls.sum(1);roots=(b>0).sum()
    if b.sum()==0:return 1.
    r=np.random.default_rng(seed);ix=r.integers(len(b),size=(1200,len(b)));den=b[ix].sum(1);rep=a[ix].sum(1)
    hi=np.quantile(rep[den>0]/den[den>0],.95)
    floor=1-.05**(1/max(roots,1))
    return min(1.,max(hi,floor))
def joint_q(x):return float(np.sort(x)[min(len(x)-1,int(np.ceil(.95*(len(x)+1)))-1)])
def radius(a,y):return np.maximum.reduce([a[:,:,1]-y,y-a[:,:,2],np.zeros_like(y)]).max(1)
def sign_eval(a,y,threshold):
    call=(confidence(a)>=threshold)&(abs(a[:,:,0])>1e-8);wrong=call&(sign(a[:,:,0])!=sign(y));return call,wrong
def choose(a,y):
    candidates=[]
    for th in [0,.25,.5,1,2,4,8,16,32,64,128]:
        c,e=sign_eval(a,y,th)
        if c.sum() and high_risk(c,e)<=.05:candidates.append((int(c.sum()),-th))
    return -max(candidates)[1] if candidates else 1e12
def eval_distribution():
    dev=load_samples('development');test=load_samples('test')
    assert not set(dev['ids'])&set(test['ids']) and len(set(test['ids']))==len(test['ids'])
    calibrations={};pr=[];qr=[];refs=[];indu=[];actions=[]
    m=dev['panel'];n=len(test['truth'])
    for name in PHYS:
        a=dev['phys_'+name];r=radius(a,dev['truth'])
        calibrations['phys_'+name]=dict(pooled=joint_q(r),worst_dev=max(joint_q(r[m==p]) for p in PANELS))
        b=test['phys_'+name];ref=test['phys_uniform'];diff=abs(b[:,:,0]-test['truth']).mean(1)-abs(ref[:,:,0]-test['truth']).mean(1)
        refs.append(dict(method=name,ref='uniform',delta=diff.mean(),ci=cluster_interval(diff)))
        tm=test['times'];route=test['routed']
        cost={'coarse':tm[:,0],'uniform':tm[:,1],'dense':tm[:,2],'robust':tm[:,3],'adaptive':tm[:,5]+np.where(route,tm[:,2],tm[:,0]),'adaptive_robust':tm[:,5]+np.where(route,tm[:,4],tm[:,3])}[name]
        for part in ['all',*PANELS]:
            ids=np.ones(n,bool) if part=='all' else test['panel']==part;z=b[ids];truth=test['truth'][ids]
            for typ,pad in calibrations['phys_'+name].items():
                inside=(truth>=z[:,:,1]-pad-1e-8)&(truth<=z[:,:,2]+pad+1e-8)
                pr.append(dict(method=name,panel=part,calibration=typ,roots=int(ids.sum()),mae=abs(z[:,:,0]-truth).mean(),
                    joint=inside.all(1).mean(),width=(z[:,:,2]-z[:,:,1]+2*pad).mean(),cpu_s_per_root=cost[ids].mean(),
                    dense_fraction=route[ids].mean() if name.startswith('adaptive') else float(name=='dense')))
    for k in POL:
        a=test['obs_'+k];threshold=choose(dev['obs_'+k],dev['truth']);calibrations['obs_'+k]=threshold
        c,e=sign_eval(a,test['truth'],threshold)
        for p in ['all',*PANELS]:
            mask=np.ones(n,bool) if p=='all' else test['panel']==p;calls=c[mask];errors=e[mask];mcount=calls.sum()
            qr.append(dict(method=k,panel=p,roots=int(mask.sum()),mae=abs(a[mask,:,0]-test['truth'][mask]).mean(),called=int(mcount),wrong=int(errors.sum()),rate=calls.mean(),
                    error=errors.sum()/mcount if mcount else np.nan,upper95=high_risk(calls,errors) if mcount else np.nan,threshold=threshold))
        if k in POL[-5:]:
            ac=test['actions'][:,POL[-5:].index(k)]
            costs=np.array([1,1,1,1,2,2])
            for aidx,name in enumerate(ACTIONS):actions.append(dict(policy=k,action=name,count=int((ac==aidx).sum()),mean_cost_nominal=1,mean_cost_if_extra_double=np.mean(costs[ac])))
    for panel in ('identity','nuisance','witness'):
        d=dict(np.load(RES/f'physics_test_{panel}.npz'));stack=np.stack([d['obs_'+k] for k in ACTIONS],1)
        for i,k in enumerate(POL[-5:]):d['obs_'+k]=stack[np.arange(len(stack)),d['actions'][:,i]]
        for k in POL:
            a=d['obs_'+k];y=d['truth'];c,e=sign_eval(a,y,calibrations['obs_'+k]);nul=abs(y)<1e-8
            indu.append(dict(panel=panel,method=k,mae=abs(a[:,:,0]-y).mean(),called=int(c.sum()),wrong=int(e.sum()),null_called=int((c&nul).sum()),null=int(nul.sum()),
                             first_effect_truth=list(y[:,0]) if panel=='witness' else [],first_effect_pred=list(a[:,0,0]) if panel=='witness' else []))
    save_json(RES/'physics_calibration4.json',calibrations);save_json(RES/'physics_controls.json',indu);save_json(RES/'physics_contrasts.json',refs)
    pd.DataFrame(pr).to_csv(RES/'physics_metrics4.csv',index=False);pd.DataFrame(qr).to_csv(RES/'query_metrics4.csv',index=False);pd.DataFrame(actions).to_csv(RES/'query_actions4.csv',index=False)
    save_npz(RES/'physics_routing.npz',ids=test['ids'],routed=test['routed'],priority=test['priority'],dev_ids=dev['ids'],dev_routed=dev['routed'])
    # Balanced noisy readings on the analytically identical pair: a model restricted to the two known hypotheses.
    # H0/H1 parameters and likelihoods are specified before sampling; this is a sensor discrimination control.
    r=np.random.default_rng(44171);cls=np.tile(np.arange(2),1000);truth=np.array([.8009430124,-.6463358077])[cls]
    witness_rows=[]
    for typ,sigma in [('legacy',1.),('acceptance',1.),('pretaper',.6)]:
        means=np.array([20.,20.]) if typ=='legacy' else np.array([16.,24.])
        obs=means[cls]+r.normal(0,sigma,len(cls));ll=-.5*((obs[:,None]-means)/sigma)**2
        odds=ll[:,0]-ll[:,1];called=abs(odds)>np.log(19);pred=np.where(odds>=0,1,-1)
        witness_rows.append(dict(arm=typ,roots=len(cls),reports=int(called.sum()),wrong=int((called&(pred!=np.sign(truth))).sum()),forced_accuracy=(pred==np.sign(truth)).mean()))
    pd.DataFrame(witness_rows).to_csv(RES/'witness_repeat.csv',index=False)
if __name__=='__main__':eval_distribution()
