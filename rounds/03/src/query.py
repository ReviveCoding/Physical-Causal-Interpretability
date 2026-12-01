import numpy as np
from scipy.special import softmax
from physics_core import available,losses,solve

ACTIONS=["history","bms","high","low"]
def action_features(pars,cur,st,ib,it,v,action):
    if action=="history":
        m=np.flatnonzero(v["mask"][:8]);return np.c_[cur[ib][:,m],cur[it][:,m]]/.45
    if action=="bms":return np.c_[st[ib,15]/.015,st[it,15]/.015,(pars[ib,3]+pars[it,3])/3.]
    j=np.argmax(v["cmd"][:8]) if action=="high" else np.argmin(v["cmd"][:8])
    return np.c_[cur[ib,j],cur[it,j]]/.06

def ent(w,labels):
    a=np.column_stack([w@(labels==v) for v in [-1,0,1]])
    return -np.sum(a*np.log(a.clip(1e-12)),axis=1)
def decide(post,pars,cur,st,v,rng):
    ib,it,effect,w=post
    take=np.argsort(-w,kind="stable")[:64];w=w[take];w/=w.sum()
    ib,it,effect=ib[take],it[take],effect[take]
    labels=np.where(effect>.15,1,np.where(effect<-.15,-1,0))
    par=np.c_[pars[ib],pars[it]]/np.tile([.15,.10,10.,16.,.3],2)
    par-=w@par
    par_squared=par**2
    H0=np.mean([ent(w[None],labels[:,j])[0] for j in range(2)])
    V0=np.sum(w@par_squared)
    ids=np.searchsorted(w.cumsum(),(np.arange(12)+.5)/12).clip(max=len(w)-1)
    scores=[]
    for action in ACTIONS:
        Z=action_features(pars,cur,st,ib,it,v,action)
        obs=Z[ids]+rng.normal(size=(len(ids),Z.shape[1]))
        err=np.sum((Z[None]-obs[:,None])**2,axis=2)
        cond=softmax(np.log(w.clip(1e-300))[None]-.5*err,axis=1)
        H=np.mean([ent(cond,labels[:,j]).mean() for j in range(2)])
        V=np.maximum(0,cond@par_squared-(cond@par)**2).sum(axis=1).mean()
        scores.append([V0-V,H0-H])
    sc=np.array(scores)
    return int(sc[:,0].argmax()),int(sc[:,1].argmax()),sc
def run(d,i,v,pars,cur,st,rng):
    base,mis=losses(cur,st,pars,v,"short")
    none,post,_=solve(pars,cur,st,v,base,14,mis,True)
    param,sign,scores=decide(post,pars,cur,st,v,rng)
    random=int(rng.integers(4));preds={"none":none}
    for a in ACTIONS:
        if a=="history":l,m=losses(cur,st,pars,v,"long")
        elif a=="bms":l,m=losses(cur,st,pars,v,"short",available(d,i,a),"fixed")
        else:
            j=np.argmax(v["cmd"][:8]) if a=="high" else np.argmin(v["cmd"][:8])
            l=base+((cur[:,j][None]-available(d,i,a)[:,None])/.06)**2;m=mis
        preds[a]=solve(pars,cur,st,v,l,14,m)
    for policy,index in [("random",random),("parameter_info",param),("sign_info",sign)]:
        preds[policy]=preds[ACTIONS[index]]
    return preds,[random,param,sign],scores
