from net6 import *
from sklearn.neighbors import NearestNeighbors
def fitaux():
 di=load('discovery');sel=load('selection');cal=load('calibration');rank=json.loads((ROOT/'fit/selection.json').read_text())['rank']; tools={}
 for seed in [17,43,97]:
  m=model(seed);fit=joblib.load(ROOT/'fit'/f'axis_{seed}.pkl')['erm'];tools[seed]={}
  for r in [1,rank]:
   e=fit[r];j=e['site'];u=e['bases']['P'];a={};caps=[];zd={};cc={}
   for cmd in [8,32,24]:
    b,z,f,y=matrices(di,m,cmd);z=z[:,:,j];caps.extend(norm((z[:,1]-z[:,0])@u).ravel() if cmd!=24 else [])
    cb,cz,cf,_=matrices(cal,m,cmd)
    for sp,x,v in [('z',z,cz[:,:,j]),('res',hidden(m,tt(b)).numpy(),hidden(m,tt(cb)).numpy())]:
     x=x.reshape(-1,x.shape[-1]);sc=StandardScaler().fit(x);nn=NearestNeighbors(n_neighbors=5,algorithm='kd_tree').fit(sc.transform(x));shape=v.shape
     dist=nn.kneighbors(sc.transform(v.reshape(-1,shape[-1])))[0][:,-1].reshape(shape[:2])
     a[cmd,sp]=(sc,nn);cc[cmd,sp]=dist
    zd[cmd]=(z,f)
   tools[seed][r]=dict(bank=a,cal=cc,cap=np.quantile(caps,.99),conditional=zd)
  print('support',seed,flush=True)
 first=[]
 for group in np.unique(cal['g']):
  ix=np.flatnonzero(cal['g']==group);order=ix[np.argsort(cal['ids'][ix])];first.extend(order[:len(ix)//2])
 first=np.array(first);remaining=sorted(set(range(len(cal['c'])))-set(first))
 # Allocate exact 512 stratified half, using deterministic hash tiebreak for odd cells.
 extra=sorted(remaining,key=lambda i:cal['ids'][i])[:512-len(first)];first=np.r_[first,np.array(extra,int)];last=np.setdiff1d(np.arange(len(cal['c'])),first)
 for r in [1,rank]:
  maxima=[]
  for seed in [17,43,97]:
   a=tools[seed][r];a['scale']={k:max(1e-8,np.quantile(v[first],.99)) for k,v in a['cal'].items()}
   maxima.extend([v[last].max(1)/a['scale'][k] for k,v in a['cal'].items() if k[0]!=24])
  lim=np.quantile(np.max(maxima,axis=0),.99)
  for seed in [17,43,97]:tools[seed][r]['lim']=lim
 joblib.dump(tools,ROOT/'fit/support.pkl',compress=1)
 # Cause-specific mixed raw-input baselines on isolated discovery contrasts
 regs={}
 x,y,_=dataset(di,32);xx=x[:,:,:,:2].reshape(len(x),2,-1);pair=np.concatenate([xx[:,0],xx[:,1],xx[:,1]-xx[:,0]],1)
 for g,groups in [('P',['A','B','ordinary']),('S',['S']),('T',['T'])]:
  use=np.isin(di['g'],groups);regs[g]=ridge(pair[use],np.diff(y[use],axis=1))
 joblib.dump(regs,ROOT/'fit/mixed_ridge.pkl')
def replay():
 di=old.realize(archived_setup('main/initial','T1',3072,initializer=True));d=load('selection');cal=load('calibration');xc=tt(dataset(cal,32)[0].reshape(-1,9,3));rows=[]
 for seed in [17,43,97]:
  ea=joblib.load(ROOT/'fit'/f'axis_{seed}.pkl')['erm'][1];site,U=ea['site'],ea['bases']['P']
  for label in ['true','permuted']:
   torch.manual_seed(seed);m=old.PhysicalTransformer();rng=np.random.default_rng(seed);x=tt(di['x'][:,:2]);y=tt(di['y'][:,:2]/32)
   if label=='permuted':y=y[np.random.default_rng(9031+seed).permutation(len(y))]
   opt=torch.optim.AdamW(m.parameters(),lr=.002,weight_decay=.01)
   for i in range(201):
    if i in [0,25,50,100,200]:
     with torch.no_grad():
      bh,zh,b,yh=matrices(d,m,32);bl,_,_,_=matrices(d,m,8);ph=out(m,tt(bh)).numpy();pl=out(m,tt(bl)).numpy();use=np.isin(d['g'],['A','B']);cmp=criterion(pp(ea['probes']['P'],feat(b,zh[:,:,site],U)),d)[0]
      rows.append(dict(seed=seed,label=label,step=i,mae=abs(ph-yh).mean(),fixed_order=cmp,signed=((np.diff(ph)-np.diff(pl))*np.sign(np.diff(yh)))[use].mean(),archive_end_gap=(m.out(m.encode(xc))-model(seed).out(model(seed).encode(xc))).abs().max().item()*32 if i==200 else None))
     torch.save(m.state_dict(),ROOT/'fit'/f'trajectory_{seed}_{label}_{i}.pt')
    if i==200:break
    ix=rng.choice(len(y),64);pr=m.out(m.encode(x[ix].reshape(-1,9,3))).reshape(-1,2);loss=(pr-y[ix]).square().mean();opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step()
 write(ROOT/'results/trajectory.json',rows)
if __name__=='__main__':fitaux();replay()

