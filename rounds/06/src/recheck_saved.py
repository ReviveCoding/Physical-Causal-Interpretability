"""Re-evaluate the sealed forecasts from the extracted package. Writes no files."""
from net6 import *
from model5 import replay
import pandas as pd
def main():
 f=json.loads((ROOT/'freeze.json').read_text())
 for k,v in f['sha256'].items():assert sha(ROOT/k)==v,k
 audit=json.loads((ROOT/'results/audit.json').read_text());maxdiff=0.;nroots=0
 for path in sorted((ROOT/'data').glob('final_*.npz')):
  d=load(path.stem);nroots+=len(d['ids']);w=d['q'].shape[1];z=np.concatenate([d['q'],np.broadcast_to(d['c'][:,None,None],(len(d['c']),w,1))],-1)
  for ix,u in enumerate([8,32,24,16]):
   tr=replay(z,np.c_[d['h'],np.full(len(d['c']),u)])
   maxdiff=max(maxdiff,np.max(abs(tr[:,:,-1]-d['y'][:,:,ix])))
 assert maxdiff<1e-7 and nroots==7168
 for r in [1,2]:
  ms=[]
  for g in ['A','B']:
   d=load('final_'+g);x,y,_=dataset(d,32);mss=[]
   for s in [17,43,97]:
    m=model(s);e=joblib.load(ROOT/'fit'/f'axis_{s}.pkl')['erm'][r];b,z=get(m,x);a=adapter_pred(m,b,e['site'],z[:,:,e['site']],features(x),e['adapters']['target']).detach().numpy()
    archive=np.load(ROOT/'results/rows'/f'{g}_base_32_{s}_{r}.npz');assert np.max(abs(a-archive['ad_target']))<1e-4
    mss.append([abs(archive['native']-y).mean(),abs(a-y).mean()])
   ms.append(np.mean(mss,0))
  actual=np.mean(ms,0);assert np.max(abs(actual-np.array(audit['numerical_recheck'][str(r)]['recomputed_native_target_effect_MAE'])[:2]))<1e-5
  print(f'rank={r}: native={actual[0]:.6f} A, corrected={actual[1]:.6f} A')
 print('Verified physical roots:',nroots,'maximum simulator discrepancy (A):',maxdiff,'sealed files:',len(f['sha256']))
if __name__=='__main__':main()

