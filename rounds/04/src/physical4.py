import argparse,time
from pci4io import *
from physics_core import BANKS,DISC,sim,dataset,observable,losses,available,solve,check_engine
from physics_run import make_witness
import query
from scipy.spatial.distance import pdist,squareform
ACTIONS=('history','bms','high','low','acceptance','pretaper')
N0=len(DISC)+1024;N1=len(DISC)+4096;NM=len(DISC)+2560

def build_data(role,panel,n):
    if panel=='witness':return make_witness()
    ctrl=panel if panel in ('identity','nuisance') else ''
    d=dataset('v4_'+role,'T1' if ctrl else panel,n,ctrl)
    if panel=='law_shift' and role=='development':
        from mechanism_data import integrate
        r=np.random.default_rng(44067);d['gamma']=r.choice([.65,1.50],n)
        current,st=integrate(d['q'],d['cap'][:,None],d['gamma'][:,None],d['cmd'][:,None,:])
        d['obs']=np.maximum(0,current[:,:,:16]+r.normal(0,.28,(n,4,16)))
        d['bms']=st[:,:,15]+r.normal(0,.01,(n,4));d['truth']=current[:,1:3,-1]-current[:,0,None,-1]
        d['event']=current[:,[0,3],:8]+r.normal(0,.035,(n,2,8))
    return d

def coarse_priority(v,pars,cur,st,bms):
    fit,mis=losses(cur,st,pars,v,'long',bms,'fixed')
    indices=np.argsort(fit,axis=1)[:,:14];q=pars[indices]
    lo=np.array([.30,.45,8.,32.,.72]);hi=np.array([.995,.94,44.,84.,1.42])
    unit=(q-lo)/(hi-lo)
    boundary=((unit<.07)|(unit>.93)).any(axis=-1).mean()
    return float(mis+boundary)

def action_scores(post,pars,cur,st,v):
    ib,it,e,w=post;ids=np.argsort(-w,kind='stable')[:64];ib,it,e,w=ib[ids],it[ids],e[ids],w[ids];w=w/w.sum()
    classes=np.where(e>.15,1,np.where(e<-.15,-1,0))
    different=(classes[:,None,:]!=classes[None,:,:]).mean(axis=-1)
    cross=w[:,None]*w[None,:]*different
    def feature(a):
        peak=np.c_[pars[ib,2],pars[it,2]]
        if a=='acceptance':return peak
        if a=='pretaper':return np.minimum(32,peak)/.6
        return query.action_features(pars,cur,st,ib,it,v,a)
    scores=[]
    for a in ACTIONS:
        z=feature(a)
        dist=squareform(pdist(z,'sqeuclidean')) if z.shape[1] else np.zeros_like(cross)
        scores.append(np.sum(cross*(-np.expm1(-dist/8))))
    return np.array(scores)

def per_root(d,i,role,panel):
    v=observable(d,i);bms=available(d,i,'bms');p=BANKS[0];t=time.process_time()
    ca,st=sim(p[:N0],v['cmd']);coarse_time=time.process_time()-t
    t=time.process_time();priority=coarse_priority(v,p[:N0],ca,st,bms);route_time=time.process_time()-t
    t=time.process_time();c1,s1=sim(p[N0:NM],v['cmd']);t1=time.process_time()-t
    t=time.process_time();c2,s2=sim(p[NM:N1],v['cmd']);t2=time.process_time()-t
    cur=np.concatenate([ca,c1,c2]);state=np.concatenate([st,s1,s2])
    data={};timing={}
    for n,kind,name,cost in [(N0,'fixed','coarse',coarse_time),(NM,'fixed','uniform',coarse_time+t1),(N1,'fixed','dense',coarse_time+t1+t2),(N0,'robust','robust',coarse_time),(N1,'robust','dense_robust',coarse_time+t1+t2)]:
        tick=time.process_time();l,m=losses(cur[:n],state[:n],p[:n],v,'long',bms,kind)
        data['phys_'+name]=solve(p[:n],cur[:n],state[:n],v,l,14,m)
        timing[name]=cost+time.process_time()-tick
    p=BANKS[1][:N0];cur,st=sim(p,v['cmd']);base,mis=losses(cur,st,p,v,'short')
    none,post,_=solve(p,cur,st,v,base,14,mis,True);scores=action_scores(post,p,cur,st,v)
    # Every policy commits before reading any optional measured value.
    seed=66189 if panel=='witness' else int(sha('v4_query'+d['ids'][i])[:13],16)
    rng=np.random.default_rng(seed)
    old_param,old_sign,_=query.decide(post,p,cur,st,v,rng)
    ratio=scores/np.array([1,1,1,1,2,2])
    acts=np.array([old_param,old_sign,int(scores[:4].argmax()),int(scores.argmax()),int(ratio.argmax())])
    data['obs_none']=none;measurement={}
    actual_peak=d['q'][i,[0,3],2];err=rng.normal(size=2);err2=rng.normal(size=2)
    if panel=='identity':err[1]=err[0];err2[1]=err2[0]
    measurement['acceptance']=actual_peak+err;measurement['pretaper']=np.minimum(32,actual_peak)+.6*err2
    for action in ACTIONS:
        m=mis
        if action=='history':l,m=losses(cur,st,p,v,'long')
        elif action=='bms':l,m=losses(cur,st,p,v,'short',bms)
        elif action in ('high','low'):
            j=np.argmax(v['cmd'][:8]) if action=='high' else np.argmin(v['cmd'][:8])
            l=base+((cur[:,j][None,:]-available(d,i,action)[:,None])/.06)**2
        else:
            expect=p[:,2] if action=='acceptance' else np.minimum(32,p[:,2])
            sd=1 if action=='acceptance' else .6
            l=base+((expect[None,:]-measurement[action][:,None])/sd)**2
        data['obs_'+action]=solve(p,cur,st,v,l,14,m)
    return data,acts,scores,priority,[timing[k] for k in ('coarse','uniform','dense','robust','dense_robust')]+[route_time],list(measurement.values())

def run(role,panel):
    out=RES/f'physics_{role}_{panel}.npz'
    if out.exists():return
    n=96 if role=='development' else 192
    if panel in ('identity','nuisance'):n=64
    d=build_data(role,panel,n);record={};actions=[];scores=[];prior=[];times=[];observed=[]
    for i in range(len(d['ids'])):
        row,a,s,flag,t,o=per_root(d,i,role,panel)
        for name,val in row.items():record.setdefault(name,[]).append(val)
        actions.append(a);scores.append(s);prior.append(flag);times.append(t);observed.append(o)
    save_npz(out,ids=d['ids'],truth=d['truth'],axis=d['axis'],actions=actions,scores=scores,priority=prior,times=times,new_readings=observed,**record)
    print('physics',role,panel,len(prior),flush=True)
if __name__=='__main__':
    from concurrent.futures import ProcessPoolExecutor
    check_engine();jobs=[(r,p) for r in ('development','test') for p in PANELS]+[('test',p) for p in ('identity','nuisance','witness')]
    with ProcessPoolExecutor(2) as ex:list(ex.map(run,*zip(*jobs)))
