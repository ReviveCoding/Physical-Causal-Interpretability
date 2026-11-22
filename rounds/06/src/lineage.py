from data6 import *
from legacy_data import setup,simulate
from history5 import roles
def obskey(h,x):return hashlib.sha256(np.asarray(h,dtype='<f4').tobytes()+np.asarray(x,dtype='<f4').tobytes()).digest()
def pk(h,c,q):return np.r_[h,c,q].astype('<f8').tobytes()
if __name__=='__main__':
 present=set();P=set();I=set();stats={};whole=set()
 for p in sorted((ROOT/'data').glob('*.npz')):
  if 'donormeta' in p.name:continue
  d=load(p.stem);oset=set();pi=set()
  for rid,h,c,q,obs in zip(d['ids'],d['h'],d['c'],d['q'],d['obs']):
   assert rid not in I;I.add(rid)
   a={obskey(h,x) for x in obs};b={pk(h,c,v) for v in q}
   assert not a&present and not b&P,(p,rid)
   a2=tuple(sorted(a));assert a2 not in whole;whole.add(a2);oset.update(a);pi.update(b)
  present.update(oset);P.update(pi);stats[p.stem]=len(d['ids'])
 def history(o,alt=False):
  clean=twoterm(o['q'],o['cap'],o['cmd']) if alt else simulate(o['q'],o['cap'][:,None],o['cmd'][:,None,:])[0]
  vals=np.where(o['mask'][:,None],np.maximum(0,clean[:,:,:8]+o['noise'][:,None]),-999)
  for h,c,q,obs in zip(o['cmd'][:,:8],o['cap'],o['q'],vals):
   for z,x in zip(q,obs):
    assert pk(h,c,z) not in P and obskey(h,x) not in present
  return len(o['q'])
 rounds=0
 for r,p,n,i,g in roles():
  o=setup(r,p,n,g,initializer=i);rounds+=history(o)
  if r.startswith('pci4/'):history(o,True)
 for folder in [R5,BASE/'Physical_Causal_R5']:
  for path in (folder/'data').glob('*.npz'):
   with np.load(path) as f:
    if {'q','cap','cmd','noise','mask'}<=set(f.files):
     o=dict(f);rounds+=history(o);history(o,True)
 write(ROOT/'fit/lineage.json',dict(roles=stats,unique_ids=len(I),unique_world_histories=len(present),unique_latent_paths=len(P),archived_roots_scanned=rounds,cross_split_or_historical_collisions=0))

