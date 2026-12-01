import os,sys,time,copy,hashlib
from pathlib import Path
import numpy as np,torch
from torch import nn
from sklearn.linear_model import Ridge,LogisticRegression
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors
from sklearn import set_config
set_config(working_memory=40)
from data import ROOT,OUT,rng,digest,simulate,realize,take,sensitivity,write_json

vendor=ROOT/"vendor"/"TwinResolve"
sys.path[:0]=[str(vendor/"experiments/interventions/TwinResolve/src"),str(vendor/"experiments/transfer/TwinResolve_Research_Transfer/src")]
from physical import PhysicalTransformer
torch.set_num_threads(1)
SEEDS=(17,43,97)
LOSSES=("R_GENERIC","R_AUGMENT","R_CONTINUE_TAPER4D","R_PHYSICS","R_PAIRED_ALL","R_MULTI_MECH")
SELECT=("S_RANDOM","S_ERROR","S_OBSERVABLE","S_DIAGNOSTIC")
SIMPLE=("C_FULL_DONOR","C_OBS_RIDGE","C_SHARED_R4","C_OBS_MLP")
def tensor(x):
    return torch.as_tensor(np.ascontiguousarray(x),dtype=torch.float32)
def encode(model,x,mode="post"):
    shape=x.shape[:-2];z=tensor(x.reshape(-1,9,3));out=[]
    with torch.inference_mode():
        for v in z.split(512):
            h=model.encode(v) if mode=="post" else (model.inp(v)+model.pos)[:,7]
            out.append(h.numpy())
    return np.concatenate(out).reshape(*shape,24)
def read(model,h):
    sh=h.shape[:-1]
    with torch.inference_mode():return (model.out(tensor(h.reshape(-1,24)))*32).numpy().reshape(sh)
def forecast(model,x):return read(model,encode(model,x))
def immutable(model):
    model.eval()
    for p in model.parameters():p.requires_grad_(False)
    return model
def qr(raw):return torch.linalg.qr(raw,mode="reduced").Q
def proj(x,u):
    if u.ndim==2:return (x@u)@u.T
    return np.einsum('ni,nir,njr->nj',x,u,u,optimize=True)
def train_base(d,seed,paired=True):
    torch.manual_seed(seed);r=np.random.default_rng(seed);m=PhysicalTransformer()
    opt=torch.optim.AdamW(m.parameters(),lr=.002,weight_decay=.01)
    x=tensor(d['x'][:,:2]);y=tensor(d['y'][:,:2]/32)
    for _ in range(200):
        ix=r.choice(len(y),64);p=m.out(m.encode(x[ix].reshape(-1,9,3))).reshape(-1,2);yy=y[ix]
        loss=(p-yy).square().mean()
        if paired:loss=loss+((p[:,1]-p[:,0])-(yy[:,1]-yy[:,0])).square().mean()
        opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step()
    return m.eval()
def axisrows(d):
    N=len(d['ids']);i=np.repeat(np.arange(N),2);k=np.tile([0,1],N)
    return i,k,d['ax'][i,k],1+k
def obs_pair(d):
    x=d['x'];i,k,m,w=axisrows(d); b=x[i,0,:,:2].reshape(len(i),-1)
    def stack(j):
        v=x[i,j,:,:2].reshape(len(i),-1)
        return np.column_stack([b,v,v-b])
    return i,k,m,w,stack(w),stack(3)
def fit_shortcuts(d,seed):
    i,k,m,w,ss,mm=obs_pair(d)
    y=d['y'][i,w]-d['y'][i,0];models={}
    for axis in range(3):
        mask=m==axis; xx=np.vstack((ss[mask],mm[mask])); yy=np.tile(y[mask],2)
        models[axis,'C_OBS_RIDGE']=make_pipeline(StandardScaler(),Ridge(alpha=2)).fit(xx,yy)
        models[axis,'C_OBS_MLP']=make_pipeline(StandardScaler(),MLPRegressor(hidden_layer_sizes=(32,16),solver='adam',learning_rate_init=.001,max_iter=120,batch_size=64,early_stopping=False,random_state=seed,tol=0,n_iter_no_change=121)).fit(xx,yy)
    return models

def alignment(model,d,seed,rank=4,shuffle=False,location="post",steps=200):
    torch.manual_seed(seed); r=rng('alignment',seed,rank,shuffle,location)
    model=immutable(model);h=tensor(encode(model,d['x'],location));y=tensor(d['y']/32)
    axis=d['ax'].copy()
    if shuffle:axis=axis[r.permutation(len(axis))]
    ax=torch.as_tensor(axis);raw=nn.Parameter(torch.randn(3,24,rank));op=torch.optim.Adam([raw],lr=.001)
    xt=tensor(d['x'][:,0])
    for kk in range(steps):
        ii=r.choice(len(y),64); k=np.tile([0,1],32);r.shuffle(k); w=1+k;idx=np.arange(64)
        rc=np.tile([0,1],32);r.shuffle(rc);don=np.where(rc==1,3,w)
        u=qr(raw)[ax[ii,k]];b=h[ii,0];delta=h[ii,don]-b
        hp=b+torch.bmm(u,torch.bmm(u.transpose(1,2),delta.unsqueeze(-1))).squeeze(-1)
        if location=="post":
            pred=model.out(hp)-model.out(b)
        else:
            v=model.inp(xt[ii])+model.pos
            orig=model.out(model.att(v)[:,-1]);v=v.clone();v[:,7]=hp
            pred=model.out(model.att(v)[:,-1])-orig
        loss=(pred-(y[ii,w]-y[ii,0])).square().mean()
        op.zero_grad();loss.backward();op.step()
    return qr(raw).detach().numpy()

def outputs(model,d,U,short,shared,seed,sensitivity_outputs=False,others=None):
    h=encode(model,d['x']);i,k,m,w=axisrows(d);base=h[i,0];y0=read(model,base);n=d['ax'][i,1-k];sh=(len(h),2)
    obs=obs_pair(d);out={}
    for suffix,don,features in [('single',w,obs[-2]),('mixed',3,obs[-1])]:
        delta=h[i,don]-base
        def effect(v):return (read(model,base+v)-y0).reshape(sh)
        target_delta=proj(delta,U[m])
        target=effect(target_delta)
        out['swap_'+suffix]=target
        out['wrong_'+suffix]=effect(proj(delta,U[n]))
        out['C_FULL_DONOR_'+suffix]=effect(delta)
        out['C_SHARED_R4_'+suffix]=effect(proj(delta,shared))
        for name in ('C_OBS_RIDGE','C_OBS_MLP'):
            vals=np.empty(len(i))
            for a in range(3):
                mask=m==a; vals[mask]=short[a,name].predict(features[mask])
            out[name+'_'+suffix]=vals.reshape(sh)
        rr=rng('rank_control',seed)
        tar=d['y'][i,w]-d['y'][i,0]
        target_norm=np.linalg.norm(target_delta,axis=1)
        randerr=[]; normerr=[]
        for v in range(16):
            u=np.linalg.qr(rr.normal(size=(24,4)))[0].astype(np.float32)
            vv=proj(delta,u); eff=effect(vv)
            randerr.append(np.abs(eff-tar.reshape(sh)))
            nv=vv*(target_norm/np.maximum(1e-12,np.linalg.norm(vv,axis=1)))[:,None]
            normerr.append(np.abs(effect(nv)-tar.reshape(sh)))
        out['randerr_'+suffix]=np.mean(randerr,axis=0);out['normerr_'+suffix]=np.mean(normerr,axis=0)
        if others is not None:
            out['complement_'+suffix]=effect(delta-target_delta)
            for name,v in others.items():
                if name=='alternate':
                    z=tensor(d['x'][i,0]);bs=encode(model,d['x'][i,0],"pre");ds=encode(model,d['x'][i,don],"pre")
                    hp=bs+proj(ds-bs,v[m]);vals=[]
                    with torch.inference_mode():
                        for j in range(0,len(z),512):
                            v0=model.inp(z[j:j+512])+model.pos;v0[:,7]=tensor(hp[j:j+512])
                            vals.extend((model.out(model.att(v0)[:,-1])*32).numpy())
                    out[name+'_'+suffix]=(np.array(vals)-y0).reshape(sh)
                else:out[name+'_'+suffix]=effect(proj(delta,v[m]))
            for scale in (0.,.5,1.5):
                out['scale'+str(scale)+'_'+suffix]=effect(scale*target_delta)
        if suffix=='mixed':
            out['nuisance_only']=effect(proj(h[i,2-k]-base,U[m]))
    return out

def pooled(model,d):
    h=encode(model,d['x']);dd=(h[:,1:]-h[:,:1]).reshape(-1,24)
    return np.linalg.svd(dd,full_matrices=False)[2][:4].T

def repair(model,d,U,seed,arm,save_steps=False,deadline=None):
    m=copy.deepcopy(model).train()
    for p in m.parameters():p.requires_grad_(True)
    xx=tensor(d['x']); yy=tensor(d['y']/32);aa=torch.as_tensor(d['ax']);u=tensor(U)
    op=torch.optim.AdamW(m.parameters(),lr=.002,weight_decay=.01);r=np.random.default_rng(seed);trace=[]; ck={}
    start=time.perf_counter()
    for stepno in range(1,201):
        if deadline is not None and time.perf_counter()>=deadline:break
        ix=r.choice(len(yy),64);y=yy[ix];ax=aa[ix];x=xx[ix]
        if arm=='R_GENERIC':
            p=m.out(m.encode(x[:,0]));loss=(p-y[:,0]).square().mean()
        else:
            h=m.encode(x.reshape(-1,9,3)).reshape(-1,4,24)
            p=m.out(h); loss=(p-y).square().mean()
            if arm in ('R_CONTINUE_TAPER4D','R_PAIRED_ALL'):
                es=torch.stack([(p[:,1]-p[:,0])-(y[:,1]-y[:,0]),(p[:,3]-p[:,2])-(y[:,3]-y[:,2]),(p[:,2]-p[:,0])-(y[:,2]-y[:,0]),(p[:,3]-p[:,1])-(y[:,3]-y[:,1])],1)
                if arm=='R_CONTINUE_TAPER4D':
                    mask=ax[:,[0,0,1,1]]==1
                    if mask.any():loss=loss+es[mask].square().mean()
                else:loss=loss+es.square().mean()
            elif arm=='R_PHYSICS':
                loss=loss+(torch.relu(-p).square()+torch.relu(p-x[:,:,8,0]).square()).mean()
            elif arm=='R_MULTI_MECH':
                terms=[]
                for k in (0,1):
                    uu=u[ax[:,k]]; part=[]
                    for donor in (1+k,3):
                        v=h[:,donor]-h[:,0];hp=h[:,0]+(uu@(uu.transpose(1,2)@v.unsqueeze(-1))).squeeze(-1)
                        e=(m.out(hp)-p[:,0])-(y[:,1+k]-y[:,0]);part.append(e.square())
                    terms.append(torch.stack(part).mean(0))
                err=torch.stack(terms,1);loss=loss+torch.stack([err[ax==a].mean() for a in (0,1,2) if (ax==a).any()]).mean()
        op.zero_grad();loss.backward();nn.utils.clip_grad_norm_(m.parameters(),1.);op.step()
        if stepno%25==0:
            trace.append([stepno,time.perf_counter()-start])
            if save_steps and (deadline is None or time.perf_counter()<deadline):ck[stepno]=copy.deepcopy(m.state_dict())
    return m.eval(),trace,ck

def basic(d,model,h=None):
    x=d['x'][:,0];p=x[:,:,0]*32;i=x[:,:8,1]*32
    if h is None:h=encode(model,x)
    f=read(model,h)
    return np.column_stack([p,p[:,-1]-p[:,-2],i[:,-1],i.std(1),(i[:,-1]-i[:,0])/7,np.max(p[:,:8]-i,1),np.mean(p[:,:8]-i,1),d['mask'].sum(1),f])
def fit_probe(h,q):return Ridge(alpha=2).fit(h,q)
def extra(h,U,center,probe):
    return np.column_stack([np.linalg.norm((h-center)@u,axis=1) for u in U]+[probe.predict(h)])
def sel_vectors(model,d,U,center,probe):
    h=encode(model,d['x'][:,0]);b=basic(d,model,h)
    v=np.column_stack([b,np.abs(d['y'][:,0]-b[:,-1]),np.eye(3)[d['ax'][:,0]],np.eye(3)[d['ax'][:,1]]])
    return v,np.column_stack([v,extra(h,U,center,probe)])
def sel_target(model,d,U):
    h=encode(model,d['x']);ii,k,m,w=axisrows(d);b=h[ii,0];v=h[ii,3]-b
    delta=read(model,b+proj(v,U[m]))-read(model,b)
    return np.abs(delta-(d['y'][ii,w]-d['y'][ii,0])).reshape(len(h),2).mean(1)

