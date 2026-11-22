import ctypes,itertools,sys,time
import numpy as np,torch,joblib
from scipy.stats import qmc
from scipy.special import softmax
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from data5 import *
from model5 import F64,loadnet
G=ctypes.CDLL(str(ROOT/'src/physics_general.so')).simulate_many
G.argtypes=[ctypes.c_int,ctypes.c_int,ctypes.c_double,F64,F64,F64,F64]
from legacy_data import BASE
PB=np.vstack([np.array(list(itertools.product(*BASE,[40.,64.],[1.]))),qmc.scale(qmc.Sobol(5,scramble=True,seed=29487).random_base2(12),[.30,.45,8,32,.72],[.995,.94,44,84,1.42])])[:4096].copy()
def general(pars,u):
    z=np.ascontiguousarray(pars,dtype='d');u=np.ascontiguousarray(u,dtype='d');curr=np.empty((len(z),len(u)));end=np.empty_like(curr);G(len(z),len(u),K,z,u,curr,end);return curr
def solve(z,cur,obs,axes,cmd):
    fit=((cur[None,:,:8]-obs[:,None,:])/.45)**2;fit=fit.sum(-1)
    misfit=np.sqrt(fit.min(1).mean()/8); k=14;idx=np.argsort(fit,axis=1,kind='stable')[:,:k]
    ib=np.repeat(idx[0],k);it=np.tile(idx[1],k); b=z[ib];t=z[it]
    core=fit[0,ib]+fit[1,it]+((b[:,3]-t[:,3])/6)**2+((b[:,4]-t[:,4])/.20)**2
    diff=((b[:,:3]-t[:,:3])/[.05,.05,3])**2;pred=[]
    for a in axes:
        score=core+np.delete(diff,a,axis=1).min(1);score-=score.min()
        w=softmax(-.5*score);h=b.copy();h[:,a]=t[:,a];eff=general(h,cmd)[:,-1]-cur[ib,-1];o=np.argsort(eff);point=eff[o[min(len(o)-1,np.searchsorted(w[o].cumsum(),.5))]];m=score<=9
        pred.append([np.clip(point,eff[m].min(),eff[m].max()),eff[m].min(),eff[m].max(),misfit])
    w=softmax(-.5*(fit[0,idx[0]]-fit[0,idx[0]].min()));return pred,np.sum(w*cur[idx[0],-1])
def features_phys(a,ax):return np.concatenate([a,np.eye(3)[ax],np.eye(3)[ax]*a[:,:,:1]],axis=2)
def getphys(role,alt,wide=False):
    d=readset(role);x,y=materialize(d,alt);axes=d['ax'];path=RES/'predictions'/f'{role}_{"alt" if alt else "nom"}_physical_raw.npz'
    if path.exists():
        with np.load(path) as v:return {k:v[k] for k in v}
    result=[];facts=[];large=[];largef=[];t=time.perf_counter()
    for i,u in enumerate(d['cmd']):
        bank=PB if wide else PB[:1096];cur=general(bank,u)
        obs=x[i,[0,3],:8,1].astype('d')*32
        out,fc=solve(bank[:1096],cur[:1096],obs,axes[i],u);result.append(out);facts.append(fc)
        if wide:
            out,fc=solve(bank,cur,obs,axes[i],u);large.append(np.array(out)[:,0]);largef.append(fc)
    out={'raw':np.array(result),'f':np.array(facts),'seconds':np.array(time.perf_counter()-t)}
    if wide:out.update(wide=np.array(large),widef=np.array(largef))
    np.savez_compressed(path,**out);return out
def neuron(net,x):
    with torch.inference_mode():
        shape=x.shape[:2];h=torch.cat([net.encode(v) for v in torch.as_tensor(x.reshape(-1,9,3)).split(512)])
        return h.reshape(*shape,24).clone()
def head(net,h):return net.head(h).squeeze(-1)*32
def align(net,x,y,ax,seed):
    z=neuron(net,x).clone();torch.manual_seed(seed);raw=torch.nn.Parameter(torch.randn(3,24,4));opt=torch.optim.Adam([raw],lr=.001)
    r=np.random.default_rng(seed);y=torch.tensor(y);ax=torch.tensor(ax);[p.requires_grad_(False) for p in net.parameters()]
    for j in range(200):
        ix=r.choice(len(z),64);o=np.tile([0,1],32);r.shuffle(o);use=np.tile([0,1],32);r.shuffle(use);don=np.where(use,3,1+o);base=z[ix,0];d=z[ix,don]-base;u=torch.linalg.qr(raw).Q[ax[ix,o]];delta=(u@(u.transpose(1,2)@d.unsqueeze(-1))).squeeze(-1)
        loss=((head(net,base+delta)-head(net,base)-(y[ix,1+o]-y[ix,0]))/32).square().mean();opt.zero_grad();loss.backward();opt.step()
    return torch.linalg.qr(raw).Q.detach().numpy()
def neural_x(x,ax,us):
    feats=[]
    for seed in (17,43,97):
        net=loadnet('LegacyAllEdges',seed); h=neuron(net,x[:,[0,3]]);b=h[:,0];diff=h[:,1]-b
        with torch.no_grad():
            base=head(net,b)
            fs=[head(net,h[:,1])-base]+[head(net,b+(diff@torch.tensor(u))@torch.tensor(u).T)-base for u in us[seed]]
        feats.append(torch.stack(fs,1).numpy())
    n=np.mean(feats,axis=0);i=np.arange(len(n))[:,None];full=np.broadcast_to(n[:,0,None],ax.shape);target=n[i,ax+1];wrong=n[i,ax[:,::-1]+1];perm=n[i,((ax+1)%3)+1]
    return np.concatenate([np.stack([full,target,wrong,perm,target-wrong,full-target],2),np.eye(3)[ax],np.eye(3)[ax]*target[:,:,None]],2)
def fit():
    d=readset('train');x,y=materialize(d);yy=y[:,1:3]-y[:,:1];pr=getphys('train',False)['raw'];px=features_phys(pr,d['ax'])
    lin=make_pipeline(StandardScaler(),Ridge(alpha=32)).fit(px.reshape(-1,px.shape[-1]),(yy-pr[:,:,0]).ravel())
    us={s:align(loadnet('LegacyAllEdges',s),x,y,d['ax'],s) for s in (17,43,97)}
    xx=neural_x(x,d['ax'],us);n,_,k=xx.shape;sc=StandardScaler().fit(xx.reshape(-1,k));a=sc.transform(xx.reshape(-1,k)).reshape(n,2,k);a=np.concatenate([a,np.ones((n,2,1))],axis=-1)
    opp=(yy.prod(1)<0)&(np.abs(yy).min(1)>=1);X=np.r_[a.reshape(-1,k+1),a[opp,0]-a[opp,1]];labs=np.r_[yy.ravel(),yy[opp,0]-yy[opp,1]]
    reg=Ridge(alpha=32,fit_intercept=False).fit(X,labs,sample_weight=np.r_[np.ones(2*n),np.full(opp.sum(),4)])
    joblib.dump((lin,us,sc,reg),MODELS/'inverse_and_paired_readouts.joblib')
def run(role,alt=False):
    d=readset(role);x,y=materialize(d,alt);lab='alt' if alt else 'nom'
    pr=getphys(role,alt,role.startswith('final'));px=features_phys(pr['raw'],d['ax']);lin,us,sc,reg=joblib.load(MODELS/'inverse_and_paired_readouts.joblib')
    residual=pr['raw'][:,:,0]+lin.predict(px.reshape(-1,px.shape[-1])).reshape(-1,2)
    v=neural_x(x,d['ax'],us);a=sc.transform(v.reshape(-1,v.shape[-1]));pair=reg.predict(np.c_[a,np.ones(len(a))]).reshape(-1,2)
    for method,f,ef in [('inverse1096',pr['f'],pr['raw'][:,:,0]),('inverseResidual',pr['f'],residual),('pairedObservation',pr['f'],pair)]+([('inverse4096',pr['widef'],pr['wide'])] if 'wide' in pr else []):
        np.savez_compressed(RES/'predictions'/f'{role}_{lab}_{method}.npz',f=f,d=ef)
if __name__=='__main__':
    if sys.argv[1]=='fit':fit()
    else:
        assert (RES/'scoring_freeze.json').exists()
        run(sys.argv[1],len(sys.argv)>2 and sys.argv[2]=='alt')
