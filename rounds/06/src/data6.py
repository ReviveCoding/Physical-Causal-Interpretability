from pathlib import Path
import os,sys,json,hashlib,itertools,collections,ctypes,time
import numpy as np
ROOT=Path(__file__).resolve().parents[1]; BASE=ROOT.parent
R5=BASE/'Physical_Causal_R5_Canonical'; R1=BASE/'r5_external/r1/branches/physical_causal/execution'
sys.path.insert(0,str(R5/'src'))
from legacy_data import step,K
from data5 import twoterm
plan=json.loads((ROOT/'protocol.json').read_text())
pid=plan['protocol_id']
def token(*args):return hashlib.sha256('|'.join(map(str,args)).encode()).hexdigest()
def write(p,d):p.write_text(json.dumps(d,indent=2,default=lambda x:x.item() if isinstance(x,np.generic) else x.tolist(),allow_nan=False))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def join(ds):return {k:np.concatenate([x[k] for x in ds]) for k in ds[0]}
def sub(d,i):return {k:v[i] for k,v in d.items()}
def save(d,name):np.savez_compressed(ROOT/'data'/name,**d)
def load(name):
 with np.load(ROOT/'data'/(name+'.npz')) as f:return dict(f)
pairs=np.array(list(itertools.combinations([16.,20.,24.,28.,32.],2)))
def history(f,a):
 n=len(a); k=5+(a[:,12]*3).astype(int); A=np.where(np.arange(8)<k[:,None],np.where(a[:,13]<.5,16,24)[:,None],8)
 B=np.insert(np.choose(np.searchsorted([.15,.50],a[:,14:21]),[8,16,24]),7,8,axis=1)
 return np.where(f[:,None]=='A',A,B), (f=='A')|((B[:,:7]==16).any(1)&(B[:,:7]==24).any(1)&(np.diff(B[:,:7],axis=1)!=0).sum(1).__ge__(2))
def render(q,c,h,noise,variant='base'):
 s,t,p=q.transpose(2,0,1);s=s.copy();C=c[:,None];pat=[8,32,24];n,w=s.shape
 if variant=='alt':
  ys=[]
  for u in pat+[0]:
   cmd=np.column_stack([h,np.full(n,u) if u else np.full(n,16)]);ys.append(twoterm(q,c,cmd))
  clean=ys[0][:,:,:8]; y=np.stack([v[:,:,-1] for v in ys],-1);s=q[:,:,0]+K*clean.sum(-1)/C
 else:
  ys=[]
  for j in range(8):s,v=step(s,t,p,C,h[:,j,None]);ys.append(v)
  clean=np.stack(ys,-1)
  y=np.stack([step(s,t,p,C,u)[1] for u in pat+[16]],-1)
 av=p*np.clip((1-s)/(1-t),0,1)
 obs=np.maximum(0,clean+noise)
 return obs,y,av,clean
def proposals(split,g,start,n):
 ids=[token(pid,split,g,i) for i in range(start,start+n)]
 def rng(v):return np.random.default_rng(int(v[:16],16))
 a=np.array([rng(v).random(32) for v in ids]);noise=np.array([rng(token(v,'meter')).normal(0,.14,(2,8)) for v in ids])
 t=.65+.22*a[:,0];c=36+34*a[:,1];s=t-(-.02+.12*a[:,2]);ok=(s>=.5)&(s<=.9)
 pl,ph=pairs[(10*a[:,3]).astype(int)].T
 orient=np.array([rng(token(v,'orientation')).random()>.5 for v in ids]);p0=np.where(orient,pl,ph);p1=pl+ph-p0
 f=np.where(a[:,4]<.5,'A','B') if g not in ['A','B'] else np.full(n,g)
 h,hok=history(f,a); u=np.choose(np.searchsorted([.08,.28,.60],a[:,23]),[8,16,24,32]);ok&=hok
 if g=='ordinary':
  s=.5+.4*a[:,2];h=np.choose(np.searchsorted([.08,.28,.60],a[:,14:22]),[8,16,24,32]);ok[:]=True
 if g=='blind':h[:]=8;ok=(s>=.5)&(s<=.9)
 s2=.5+.4*a[:,6];t2=.65+.22*a[:,7]; changeS=a[:,5]<.5
 if g in ['S','mixS']:changeS[:]=True
 if g in ['T','mixT']:changeS[:]=False
 sn=np.where(changeS,s2,s);tn=np.where(changeS,t,t2)
 if g in ['S','T','eqA','eqP','mixS','mixT']:ok&=(abs(sn-s)+abs(tn-t)>=.04)
 q0=np.stack([s,t,p0],-1); q1=q0.copy();q1[:,2]=p1
 if g in ['S','T','eqA','eqP']:q1[:,:2]=np.stack([sn,tn],-1)
 if g in ['S','T','eqP','noise','id']:q1[:,2]=p0
 q=np.stack([q0,q1],1)
 if g.startswith('mix'):
  q2=q0.copy();q2[:,:2]=np.stack([sn,tn],-1);q3=q2.copy();q3[:,2]=p1;q=np.stack([q0,q1,q2,q3],1)
 noise=noise if g=='noise' else np.broadcast_to(noise[:,:1],(n,q.shape[1],8))
 obs,y,av,_=render(q,c,h,noise);dh=y[:,1]-y[:,0]; delta=abs(obs[:,1]-obs[:,0])
 if g in ['A','B']:ok&=(abs(dh[:,1])>=1)&(abs(dh[:,0])<=.05)&(delta[:,-1]<=.5)&(abs(obs[:,1].max(1)-obs[:,0].max(1))<=.5)&(delta[:,:7].max(1)>1)
 if g=='eqA':ok&=(abs(np.diff(av)[:,0])<=.5)&(delta[:,:7].max(1)>1)
 if g=='eqP':ok&=(abs(np.diff(av)[:,0])>=3)&(delta[:,:7].max(1)>1)
 if g=='blind':ok&=(abs(dh[:,1])>=1)&(delta.max(1)<1e-10);obs[:,1]=obs[:,0]
 if g.startswith('mix'):
  d2=y[:,2,1]-y[:,0,1];d1=dh[:,1];ok&=(d1*d2<0)&(abs(d1)>=1)&(abs(d2)>=1)
 return sub(dict(ids=np.array(ids),g=np.full(n,g),f=f,q=q,c=c,h=h,u=u,noise=noise,obs=obs,y=y,av=av),ok)
def collect(split,g,n):
 seen=0; rows=[];count=0
 while count<n and seen<2000000:
  batch=min(max(256,2*(n-count)),8192,2000000-seen);d=proposals(split,g,seen,batch);seen+=batch
  rows.append(d);count+=len(d['c'])
 if count<n:raise RuntimeError((split,g,count,seen))
 log[split+'/'+g]={'proposed_including_last_batch':seen,'accepted':n}
 return sub(join(rows),slice(n))
def fixed():
 rows=[];seen=0;count=collections.Counter();queues=collections.defaultdict(lambda:[[],[]])
 while sum(count.values())<512 and seen<2000000:
  d=proposals('final','fixed',seen,1024);seen+=1024
  for i, fam in enumerate(d['f']):
   if count[fam]>=256:continue
   dy=abs(d['y'][i,0,2]-d['y'][i,1,2]);typ=0 if dy>=1 else 1 if dy<=.05 else -1
   if typ<0:continue
   low=np.argmin(d['q'][i,:,2]);key=(fam,int(d['obs'][i,low,-1]),int(d['c'][i]/5));v=sub(d,slice(i,i+1));q=queues[key]
   if q[1-typ]:
    partner=q[1-typ].pop(0);rows.extend([v,partner] if typ==0 else [partner,v]);count[fam]+=1
   else:q[typ].append(v)
 assert len(rows)==1024
 log['final/fixed']={'proposals':seen,'blocks':512};return join(rows)
def dataset(d,u,variant='base'):
 q=d['q'];n,w=q.shape[:2];h=d['h'];u=np.broadcast_to(u,(n,));noise=d['noise']
 if variant=='noisy':noise=np.array([np.random.default_rng(int(token(i,'stress-noise')[:16],16)).normal(size=8) for i in d['ids']])[:,None]
 obs,y,_,_=render(q,d['c'],h,noise,variant) if variant in ['alt','noisy'] else (d['obs'],d['y'],None,None)
 obs=obs.copy();mask=np.ones((n,8),bool)
 if variant=='missing':obs[:,:,3:5]=obs[:,:,2:3];mask[:,3:5]=False
 yy=np.take_along_axis(y,np.broadcast_to(np.choose(np.searchsorted([9,17,25],u),[0,3,2,1])[:,None,None],(n,w,1)),2)[:,:,0]
 x=np.zeros((n,w,9,3),'f');x[:,:,:8,0]=h[:,None,:]/32;x[:,:,:8,1]=obs/32;x[:,:,8,0]=u[:,None]/32;x[:,:,8,2]=1
 return x,yy,mask
log={}
if __name__=='__main__':
 for role,n in [('discovery',4096),('selection',1536),('calibration',1024),('adapter_train',4096)]:
  sets=[collect(role,g,n//4) for g in ['A','B','ordinary']]
  for j,g in enumerate(['S','T','noise','eqA','eqP']):sets.append(collect(role,g,(n//4+4-j)//5))
  save(join(sets),role);print(role,flush=True);write(ROOT/'logs'/'proposals.json',log)
 for g,n in [('A',1024),('B',1024),('ordinary',1024),('eqA',512),('eqP',512),('noise',512),('id',256),('blind',256),('mixS',512),('mixT',512)]:
  save(collect('final',g,n),'final_'+g);print('blind generation',g,flush=True);write(ROOT/'logs'/'proposals.json',log)
 save(fixed(),'final_fixed');write(ROOT/'logs'/'proposals.json',log)

