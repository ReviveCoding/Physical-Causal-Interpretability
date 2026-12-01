from net6 import *
from inverse5 import PB,general,solve
from model5 import BANK,replay
from scipy.special import softmax
from functools import lru_cache
S=[17,43,97]
DOUT=ROOT/'results'/'rows';DOUT.mkdir(exist_ok=True)
@lru_cache(512)
def curves(h,u):
 cmd=np.array([*h,u],float);return (replay(BANK[None],cmd[None])[0],general(PB[:1096],cmd))
def physical(d,x,mixed=False):
 f=np.zeros(x.shape[:2]+(2,));fx=[]
 for i,h in enumerate(d['h']):
  u=round(x[i,0,-1,0]*32);b,l=curves(tuple(h),u);v=x[i,:,:8,1]*32
  for j,(bank,scale,k) in enumerate([(b,.5,16),(l,.45,14)]):
   delta=(v[:,None]-bank[None,:,:8])/scale
   loss=np.where(abs(delta)<1,.5*delta**2,abs(delta)-.5).mean(-1) if not j else .5*(delta**2).sum(-1)
   ix=np.argsort(loss,axis=1,kind='stable')[:,:k];f[i,:,j]=(softmax(-np.take_along_axis(loss,ix,axis=1),axis=1)*bank[ix,-1]).sum(1)
  if mixed:
   a=0 if d['g'][i]=='mixS' else 1
   pred,_=solve(PB[:1096],l,v[[0,3]],np.array([2,a]),np.array([*h,u]));fx.append(np.asarray(pred)[:,0])
 return f,np.array(fx)
def flat(x):return np.concatenate([x[...,0]*32,x[...,:8,1]*32],-1)
def common(d,u,variant,regs):
 x,y,mask=dataset(d,u,variant);b=features(x,mask);cmd=x[...,0]*32;h=x[...,:8,1]*32;cap=np.clip(b[...,1],0,b[...,0]);p=dict(y=y,last=cap,peak=np.minimum(b[...,2],b[...,0]),same=np.minimum(b[...,5],b[...,0]))
 dec=(np.ptp(cmd[...,-4:],-1)<=.5)&mask[:,-3:].all(1)[:,None]&(h[...,-3]>=h[...,-2])&(h[...,-2]>=h[...,-1])&(h[...,-3]>0)
 p['taper']=np.where(dec,np.minimum(b[...,0],h[...,-1]*np.sqrt(h[...,-1]/np.maximum(h[...,-3],1e-5))),cap)
 for name,reg in regs.items():p[name]=pp(reg,flat(x))
 f,e=physical(d,x,len(d['q'][0])==4);p.update(physics256=f[:,:,0],inverse1096=f[:,:,1])
 if len(e):p['inverse_effect']=e
 return p
def apply_adapter(m,entry,arm,base,z,b):
 return adapter_pred(m,base,entry['site'],z,b,entry['adapters'][arm]).detach().numpy()
def support(a,cmd,sp,arr):
 sc,tree=a['bank'][cmd,sp];shape=arr.shape[:-1];ds=tree.kneighbors(sc.transform(arr.reshape(-1,arr.shape[-1])))[0][:,-1]
 return (ds/a['scale'][cmd,sp]).reshape(shape)
def evaluate(m,mi,entry,init,aux,d,u,variant,don,ok):
 base,zz,b,y=matrices(d,m,u,variant);j=entry['site'];z=zz[:,:,j];bs=entry['bases'];f=out(m,tt(base)).numpy();res={'native':f}
 for name in entry['adapters']:res['ad_'+name]=apply_adapter(m,entry,name,base,z,b)
 # post-fit read/write diagnostics: zero write equals native. Permute calibration read coordinates within matching schedule only.
 bperm=np.array(z); cc=32 if isinstance(u,np.ndarray) else u
 bankz,_=aux['conditional'][cc]
 for i in range(len(z)):
  ix=(int(d['ids'][i][:12],16)%len(bankz)); bperm[i]=bankz[ix,np.arange(z.shape[1])%2]
 res['ad_read_replaced']=apply_adapter(m,entry,'target',base,bperm,b)
 for name,U in bs.items():
  res['probe_'+name]=pp(entry['probes'][name],feat(b,z,U))
 res['probe_b']=pp(entry['b_only'],b);res['probe_A']=pp(entry['a_probe'],feat(b,z,bs['P']))
 x,_,_=dataset(d,u,variant);_,iz=get(mi,x);res['probe_init']=pp(init['probes']['P'],feat(b,iz[:,:,init['site']],init['bases']['P']))
 if len(z[0])==4:
  dz=z[:,3]-z[:,0];mixed=[]
  for name in ['P','S' if d['g'][0]=='mixS' else 'T']:
   U=bs[name];delta=(dz@U)@U.T;origin=move(m,tt(base[:,0]),j,tt(delta));p=out(m,origin).numpy()-f[:,0]
   pc=apply_adapter(m,entry,'target',origin.numpy(),z[:,0]+delta,b[:,0])-res['ad_target'][:,0];mixed.append([p,pc])
  res['mixed_effect']=np.array(mixed).transpose(2,0,1)
  xx=x[...,:2].reshape(len(x),4,18);pair=np.c_[xx[:,0],xx[:,3],xx[:,3]-xx[:,0]];reg=joblib.load(ROOT/'fit/mixed_ridge.pkl')
  res['mixed_ridge']=np.stack([reg[name].predict(pair) for name in ['P','S' if d['g'][0]=='mixS' else 'T']],1)
  return res
 delta=z-z[:,::-1];P=bs['P'];vec=(delta@P)@P.T;vec_norm=norm(vec);erased=edit(m,base,j,-vec);res['erase']=erased
 for name in ['pooled','wrong','grad','rand','shuffle','S','T']:
  U=bs[name];v=(delta@U)@U.T;v_norm=norm(v);length=np.minimum(np.minimum(v_norm,vec_norm),aux['cap']);res['len_'+name]=length[:,:,0]
  res['equalT_'+name]=edit(m,base,j,-vec*length/np.maximum(vec_norm,1e-12));res['equalV_'+name]=edit(m,base,j,-v*length/np.maximum(v_norm,1e-12));res['full_'+name]=edit(m,base,j,-v)
 res['fullsegment']=edit(m,base,j,-delta)
 for frac in [.25,.5,.75]:res['dose_'+str(frac)]=edit(m,base,j,-vec*frac)
 if don is not None:
  za,zn=don;za=za[:,:,j];zn=zn[:,:,j];dz=za-za[:,::-1];dn=zn-zn[:,::-1]
  for key,v in [('oriented',(dz@P)@P.T),('reversed',-(dz@P)@P.T),('generic',(dz@bs['pooled'])@bs['pooled'].T),('sameP',(dn@P)@P.T)]:
   v=v*ok[:,None,None];res['rescue_'+key]=edit(m,base,j,-vec+v)
   if key=='oriented':
    for wet,dd in [('restore',-vec+v),('erase',-vec)]:
     h=hidden(m,move(m,tt(base),j,tt(dd))).numpy()
     res['dist_'+wet]=np.maximum(support(aux,u,'res',h),support(aux,u,'z',z+dd)).max(1)
    for name in ['grad','rand']:
     U=bs[name];v2=(dz@U)@U.T;v0=(delta@U)@U.T;res['rescue_control_'+name]=edit(m,base,j,-v0+v2*ok[:,None,None])
  res['donor_ok']=ok.copy()
 # Conditional deletion with observable discovery history strata.
 if isinstance(u,int):
  zb,fb=aux['conditional'][u];lookup={}
  tr=load('discovery')
  for k,qf,cell in zip(np.repeat(tr['f'],2),fb.reshape(-1,10),zb.reshape(-1,8)):
   lookup.setdefault((k,int(qf[1]),int(qf[2])),[]).append(cell)
  lookup={k:np.mean(v,0) for k,v in lookup.items() if len(v)>=30};change=np.zeros_like(z);valid=np.zeros(z.shape[:2],bool)
  for i in range(len(z)):
   for w in range(z.shape[1]):
    key=(d['f'][i],int(b[i,w,1]),int(b[i,w,2]))
    if key in lookup:change[i,w]=((lookup[key]-z[i,w])@P)@P.T;valid[i,w]=True
  res['cond']=edit(m,base,j,change);res['cond_valid']=valid
 return res
def evaluate_main(mode):
 rank=json.loads((ROOT/'fit/selection.json').read_text())['rank'];rs=[1,rank];regs=joblib.load(ROOT/'fit/reg.pkl');supportbank=joblib.load(ROOT/'fit/support.pkl')
 if mode=='final':assert (ROOT/'freeze.json').is_file();names=['A','B','ordinary','fixed','eqA','eqP','noise','id','blind','mixS','mixT']
 else:names=['calibration']
 # Models and fitted axes are immutable throughout this scoring run.
 fitted={}
 for name in names:
  role='final_'+name if mode=='final' else name;d=load(role)
  variants=['base','alt','noisy','missing'] if name in ['A','B','ordinary'] else ['base']
  for variant in variants:
   for cmd in ([24] if name=='fixed' else [32] if name.startswith('mix') else [8,32,'real'] if name in ['ordinary','calibration'] else [8,32]):
    u=d['u'] if cmd=='real' else cmd;key=f'{name}_{variant}_{cmd}';same=common(d,u,variant,regs);np.savez_compressed(DOUT/(key+'_common'),**same)
    for seed in S:
     if seed not in fitted:
      fitted[seed]=(model(seed),model(seed,'init'),joblib.load(ROOT/'fit'/f'axis_{seed}.pkl'),model(seed,'model'))
     m,mi,e,paired=fitted[seed];xa=dataset(d,u,variant)[0];same_paired=out(paired,tt(get(paired,xa)[0])).numpy()
     don=None;ok=None
     if name in ['A','B','calibration'] and variant=='base' and cmd!='real':
      donor1=load('donor_'+role);donor2=load('null_'+role);don=[get(m,dataset(v,u)[0])[1] for v in [donor1,donor2]];ok=load('donormeta_'+role)['ok']
     for r in rs:
      res=evaluate(m,mi,e['erm'][r],e['init'][r],supportbank[seed][r],d,u,variant,don,ok);res['paired_reference']=same_paired;np.savez_compressed(DOUT/(key+f'_{seed}_{r}'),**res)
   print('scored',name,variant,flush=True)
if __name__=='__main__':evaluate_main(sys.argv[1])

