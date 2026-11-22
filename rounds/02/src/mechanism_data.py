import numpy as np
from followup_io import BASE
from data import setup,rng,digest,COMB,K,simulate
STYLES=('short','long','bms')
PANELS=('T1','T2','T3','T4','continuous','law_shift')
def integrate(q,c,g,u):
    s,t,p=np.moveaxis(q,-1,0);u0=np.maximum(1-s,0)
    cur=[];state=[]
    for j in range(u.shape[-1]):
        limit=np.minimum(u[...,j],p)
        cross=(1-t)*np.power(np.maximum(limit/p,0),1/g)
        dt=np.clip((u0-cross)*c/np.maximum(limit*K,1e-14),0,1)
        mid=np.maximum(0,u0-dt*limit*K/c);rem=1-dt
        k=K*p/(c*np.power(1-t,g))
        a=g-1;safe=np.where(abs(a)<1e-7,1.,a)
        # Normalise by the start-of-taper state for stable finite-time and exponential branches.
        term=1+a*k*rem*np.maximum(mid,1e-20)**a
        general=mid*np.exp(np.clip(-np.log(np.maximum(term,1e-20))/safe,-600,600))
        end=np.where(abs(a)<1e-7,mid*np.exp(-k*rem),np.where(term<=0,0,general))
        end=np.where(limit<=0,u0,np.minimum(u0,np.maximum(0,end)))
        cur.append((u0-end)*c/K);state.append(1-end);u0=end
    return np.stack(cur,-1),np.stack(state,-1)

def generate(role,panel,n,control=''):
    r=rng('pci_v2_mechanism',role,panel,control)
    if panel.startswith('T'):
        raw=setup('pci_v2/mech/'+role+'/'+control,panel,n)
        ids=raw['ids'];q=raw['q'].copy();cap=raw['cap'];axis=raw['ax'];sub=raw['sub']
        commands=np.column_stack([r.choice([8.,16.,24.,32.],(n,8)),raw['cmd']]);gamma=np.ones(n)
        mask=np.column_stack([raw['mask'],raw['mask']]);noise=np.where((panel=='T4')&(sub==0),1.,.14)
    else:
        ids=np.array([digest('pci_v2/mech',role,panel,control,j) for j in range(n)])
        axis=np.array([COMB[j%3] for j in range(n)]);sub=np.arange(n)%3
        lo=np.array([.4,.54,11.]);hi=np.array([.98,.88,36.]);init=r.uniform(lo,hi,size=(n,3));alt=r.uniform(lo,hi,size=(n,3))
        q=np.repeat(init[:,None,:],4,axis=1);ii=np.arange(n)
        for k in range(2):
            q[ii,k+1,axis[:,k]]=alt[ii,axis[:,k]];q[ii,3,axis[:,k]]=alt[ii,axis[:,k]]
        cap=r.uniform(38,76,n)
        gamma=r.uniform(.9,1.1,n) if panel=='continuous' else r.choice([.55,1.65],n)
        commands=r.choice([6.,10.,16.,22.,28.,36.],(n,17));mask=np.ones((n,16),bool);noise=np.full(n,.28)
    if control=='identity':q[:]=q[:,:1]
    if control=='nuisance':
        q[:,1]=q[:,0];q[:,3]=q[:,2]
    cur,s=integrate(q,cap[:,None],gamma[:,None],commands[:,None,:])
    measured=np.maximum(0,cur[:,:,:16]+r.normal(size=(n,4,16))*noise[:,None,None])
    # Same-state negative control is paired with the identical recorded history.
    if control=='identity':measured[:,3]=measured[:,0]
    bms=s[:,:,15]+r.normal(0,.01,(n,4))
    if control=='identity':bms[:,3]=bms[:,0]
    capobs=cap+r.normal(0,1,n)
    return dict(ids=ids,panel=panel,q=q,axis=axis,cmd=commands,mask=mask,obs=measured,cap=cap,gamma=gamma,bms=bms,capobs=capobs,truth=cur[:,1:3,-1]-cur[:,0,None,-1],sub=sub)

def validate_engine():
    d=generate('unit','T1',24)
    original,_=simulate(d['q'],d['cap'][:,None],d['cmd'][:,None,:]);v,_=integrate(d['q'],d['cap'][:,None],d['gamma'][:,None],d['cmd'][:,None,:])
    err=float(np.max(abs(v-original)));assert err<1e-8 and (v>=-1e-10).all() and (v<=d['cmd'][:,None,:]+1e-8).all()
    return err
