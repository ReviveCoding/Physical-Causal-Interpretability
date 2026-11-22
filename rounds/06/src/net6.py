from data6 import *
sys.path.insert(0,str(R1/'src'))
import models as old
from data import setup as archived_setup
import torch,joblib
from torch import nn
from torch.nn import functional as F
from scipy.linalg import eigh
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import HistGradientBoostingRegressor
torch.set_num_threads(1)
torch.backends.mha.set_fastpath_enabled(False)
def tt(v):return torch.as_tensor(np.ascontiguousarray(v),dtype=torch.float32)
def model(seed,kind='erm'):
 if kind=='init':
  torch.manual_seed(seed);m=old.PhysicalTransformer()
 else:
  f=R1/'models'/('main_'+str(seed)+'.pkl');assert sha(f)==plan['E0_integrity']['checkpoints_sha256_by_seed'][str(seed)]
  m=joblib.load(f)[kind]
 return m.eval().requires_grad_(False)
def core(m,x):
 a=m.att;inp=m.inp(x)+m.pos;q,k,v=F.linear(inp,a.self_attn.in_proj_weight,a.self_attn.in_proj_bias).reshape(-1,9,3,3,8).unbind(2)
 weights=torch.softmax((q[:,-1,None]*k).sum(-1)/(8**.5),1);terms=v*weights[...,None]
 base=inp[:,-1]+a.self_attn.out_proj(terms.sum(1).flatten(1))
 sites=torch.stack([terms[:,:8].sum(1),terms[:,:4].sum(1),terms[:,4:8].sum(1)],2).reshape(-1,9,8)
 return base,sites
def hidden(m,base):
 a=m.att;z=a.norm1(base);return a.norm2(z+a.linear2(a.dropout(a.activation(a.linear1(z)))))
def out(m,b):return m.out(hidden(m,b))*32
def move(m,base,site,delta):
 W=m.att.self_attn.out_proj.weight[:,(site//3)*8:(site//3+1)*8];return base+F.linear(delta,W)
def edit(m,base,site,delta):return out(m,move(m,tt(base),site,tt(delta))).detach().numpy()
def get(m,x):
 sh=x.shape[:-2];t=tt(x.reshape(-1,9,3))
 with torch.no_grad():
  res=[core(m,b) for b in t.split(512)]
 return tuple(torch.cat([v[j] for v in res]).numpy().reshape(*sh,*res[0][j].shape[1:]) for j in [0,1])
def features(x,mask=None):
 h=x[...,:8,1]*32;u=x[...,8,0]*32;cmd=x[...,:8,0]*32; ix=np.max(np.where(cmd==u[...,None],np.arange(8),-1),-1)
 matched=np.take_along_axis(h,np.where(ix<0,7,ix)[...,None],-1)[...,0]
 count=np.full(h.shape[:-1],8.) if mask is None else np.broadcast_to(mask.sum(1)[:,None],u.shape)
 return np.stack([u,h[...,-1],h.max(-1),h.mean(-1),(h*(np.arange(8)-3.5)).sum(-1)/42,matched,cmd[...,-1],cmd.mean(-1),(cmd==u[...,None]).sum(-1),count],-1)
def matrices(d,m,u,variant='base'):
 x,y,mask=dataset(d,u,variant);base,z=get(m,x);return base,z,features(x,mask),y
def direction(cov,den,r):
 E=eigh(cov,den+np.eye(8)*(.01*np.trace(den)/8+1e-6))[1][:,::-1];return np.linalg.qr(E[:,:r])[0].astype('f')
def feat(b,z,U):
 return np.concatenate([b,z@U],-1)
def ridge(x,y,alpha=1):
 return make_pipeline(StandardScaler(),Ridge(alpha=alpha)).fit(x.reshape(-1,x.shape[-1]),y.ravel())
def pp(pipe,x):return pipe.predict(x.reshape(-1,x.shape[-1])).reshape(x.shape[:-1])
def ordered(pred,truth):
 return (1+np.sign((pred[:,1]-pred[:,0])*(truth[:,1]-truth[:,0])))/2
def criterion(pred,d):
 truth=d['q'][:,:,2];order=ordered(pred,truth)
 return (np.mean([order[d['g']==g].mean() for g in ['A','B','eqA']]),-abs(pred-truth).mean())
def norm(x):return np.linalg.norm(x,axis=-1,keepdims=True)
def discovery(m,seed,kind):
 tr=load('discovery');va=load('selection');base,zt,b,y=matrices(tr,m,32);_,zv,bv,_=matrices(va,m,32)
 target=tr['q'][:,:,2];res={};sheets=[]
 gradient=torch.autograd.grad(out(m,base0:=tt(base).requires_grad_(True)).sum(),base0)[0].numpy()
 grad=gradient@m.att.self_attn.out_proj.weight.detach().numpy()
 for site in range(9):
  zd=zt[:,:,site]; z=zd[:,1]-zd[:,0];cls=np.where(np.isin(tr['g'],['A','B']),'P',tr['g']); mats={}
  for g in ['P','S','T','noise']:
   v=z[cls==g].astype('d');mats[g]=v.T@v/len(v)
  pool=z.T@z/len(z);gg=grad.reshape(-1,24)[:,8*(site//3):8*(site//3+1)]; gc=gg.T@gg/len(gg)
  sh=cls.copy();ii=np.flatnonzero(np.isin(cls,['P','S','T']));sh[ii]=np.random.default_rng(seed).permutation(cls[ii]);v=z[sh=='P'];v2=z[np.isin(sh,['S','T','noise'])]
  for rank in [1,2,4]:
   bases={g:direction(mats[g],np.mean([a for k,a in mats.items() if k!=g],0),rank) for g in ['P','S','T']}
   bases.update(pooled=eigh(pool)[1][:,-rank:].astype('f'),grad=eigh(gc)[1][:,-rank:].astype('f'),shuffle=direction(v.T@v/len(v),v2.T@v2/len(v2),rank))
   rng=np.random.default_rng(9163+seed*11+site);scores={};probes={}
   def score(u):
    pipe=ridge(feat(b,zd,u),target);return criterion(pp(pipe,feat(bv,zv[:,:,site],u)),va),pipe
   for k,u in bases.items():scores[k],probes[k]=score(u)
   randomscores=[]
   for j in range(64):
    U=np.linalg.qr(rng.normal(size=(8,rank)))[0].astype('f');sc,pr=score(U);randomscores.append(sc[0])
    if 'rand' not in scores or sc>scores['rand']:bases['rand']=U;scores['rand']=sc;probes['rand']=pr
   wrong=max(['S','T'],key=lambda g:scores[g]);bases['wrong']=bases[wrong];probes['wrong']=probes[wrong]
   sheets.append(dict(site=site,rank=rank,kind=kind,seed=seed,scores={k:list(v) for k,v in scores.items()},random64=randomscores))
   if rank not in res or scores['P']>res[rank]['score']:
    res[rank]=dict(site=site,score=scores['P'],bases=bases,probes=probes,b_only=ridge(b,target),a_probe=ridge(feat(b,zd,bases['P']),tr['av']),wrong=wrong)
 write(ROOT/'logs'/f'search_{kind}_{seed}.json',sheets)
 return res
def training_u(d):
 u=d['u'].copy()
 for g in np.unique(d['g']):
  if g!='ordinary':
   ix=np.flatnonzero(d['g']==g);u[ix]=np.resize([32,8],len(ix))
 return u
arms={'target':('P','P'),'pt':('pooled','P'),'tp':('P','pooled'),'generic':('pooled','pooled'),'wrong':('wrong','wrong'),'random':('rand','rand'),'direct':('P','P')}
def adapter_pred(m,base,where,z,b,a,weights=None):
 U,V,mean,sd,scale,W,bias,direct=a
 val=(torch.cat((tt(b),tt(z)@tt(U)),-1)-tt(mean))/tt(sd)
 W,bias=(tt(W),tt(bias)) if weights is None else weights
 o=torch.tanh(val@W+bias)*2*tt(scale)
 return out(m,tt(base))+o.sum(-1)/np.sqrt(W.shape[-1]) if direct else out(m,move(m,tt(base),where,o@tt(V).T))
def train_adapters(m,entry,seed):
 d=load('adapter_train');di=load('discovery');site=entry['site'];base,z,b,y=matrices(d,m,training_u(d));_,zd,bd,yd=matrices(di,m,training_u(di));z=z[:,:,site];zd=zd[:,:,site];results={}
 for name,(r,w) in arms.items():
  U=entry['bases'][r];V=entry['bases'][w];rank=U.shape[1];f=feat(bd,zd,U);scale=np.std(zd@V,axis=(0,1)) if name!='direct' else np.std(yd)
  W=nn.Parameter(torch.zeros(10+rank,rank));bias=nn.Parameter(torch.zeros(rank));opt=torch.optim.Adam([W,bias],lr=.005)
  a=[U,V,f.mean((0,1)),np.maximum(f.std((0,1)),1e-6),scale,None,None,name=='direct'];rs=np.random.default_rng(seed)
  for it in range(400):
   i=rs.integers(len(d['c']),size=128);j=rs.integers(2,size=128);pred=adapter_pred(m,base[i,j],site,z[i,j],b[i,j],a,(W,bias))
   loss=F.huber_loss(pred,tt(y[i,j]));opt.zero_grad();loss.backward();opt.step()
  a[5:7]=[W.detach().numpy(),bias.detach().numpy()];results[name]=a
 return results
def hook(m,d):
 worst=0
 for u in [8,32,24,d['u']]:
  x=dataset(d,u)[0].reshape(-1,9,3)
  with torch.no_grad():
   for x0 in tt(x).split(512):worst=max(worst,(m.out(m.encode(x0))*32-out(m,core(m,x0)[0])).abs().max().item())
 assert worst<=1e-4,worst
 return worst
if __name__=='__main__':
 import resource
 seeds=[17,43,97];allm={};sh={}
 for seed in seeds:
  m=model(seed);sh[seed]=hook(m,load('calibration'));olddev=old.realize(archived_setup('main/dev','T1',512));xx=tt(olddev['x'].reshape(-1,9,3));sh[str(seed)+'_old']=(m.out(m.encode(xx))*32-out(m,core(m,xx)[0])).abs().max().item();assert sh[str(seed)+'_old']<=1e-4
  allm[seed]={k:discovery(model(seed,k),seed,k) for k in ['erm','init']};print('searched',seed,flush=True)
 rank=max([2,4],key=lambda r:np.mean([allm[s]['erm'][r]['score'][0] for s in seeds]));write(ROOT/'fit'/'selection.json',dict(rank=rank,hook=sh))
 for seed in seeds:
  for r in [1,rank]:allm[seed]['erm'][r]['adapters']=train_adapters(model(seed),allm[seed]['erm'][r],seed)
  joblib.dump(allm[seed],ROOT/'fit'/f'axis_{seed}.pkl');print('adapters',seed,flush=True)
 d=load('adapter_train');v=load('selection');x,y,_=dataset(d,training_u(d)); xv,yv,_=dataset(v,training_u(v))
 def flat(x):return np.concatenate([x[...,0]*32,x[...,:8,1]*32],-1)
 x=flat(x).reshape(-1,17);xv=flat(xv).reshape(-1,17);regs={}
 for typ in ['ridge','boost']:
  fits=[(Ridge(alpha=a) if typ=='ridge' else HistGradientBoostingRegressor(max_iter=150,learning_rate=.07,max_leaf_nodes=a,min_samples_leaf=25,random_state=17)) for a in ([.1,1,10] if typ=='ridge' else [7,15])]
  vals=[make_pipeline(StandardScaler(),f).fit(x,y.ravel()) for f in fits];regs[typ]=min(vals,key=lambda f:abs(f.predict(xv)-yv.ravel()).mean())
 joblib.dump(regs,ROOT/'fit'/'reg.pkl')

