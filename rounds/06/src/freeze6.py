from net6 import *
from datetime import datetime,timezone
import platform
from scipy.stats import norm as gaussian
def freeze():
 assert not (ROOT/'freeze.json').exists()
 for k,p in [('archive_sha256',BASE/'outputs/physical_causal_round5_results/Physical_Causal_All_Results_Through_Round5.zip')]:
  assert sha(p)==plan['E0_integrity'][k]
 assert sha(R5/'src/fast.cpp')==plan['generator']['primary_sha256'] and sha(R5/'src/data5.py')==plan['generator']['shift_sha256']
 assert sha(ROOT/'protocol.json')=='b4722a29abe7680fc9b2d777778fe40ebd0414a8ecb3c742e8b3aadac9c948e7'
 stats=json.loads((ROOT/'fit/lineage.json').read_text());assert not stats['cross_split_or_historical_collisions']
 sel=json.loads((ROOT/'fit/selection.json').read_text());d=load('calibration');results=[]
 for r in [1,sel['rank']]:
  rootmat=[]
  for seed in [17,43,97]:
   def read(u):return dict(np.load(ROOT/'results/rows'/f'calibration_base_{u}_{seed}_{r}.npz'))
   hi,lo,ordinary=read(32),read(8),read('real');y=d['y'][:,:,1];yr=dataset(d,d['u'])[1]
   ae=lambda v:abs(v-y).mean(1)
   measures=[(np.sign(np.diff(y)[:,0])*(np.diff(hi['native'])-np.diff(lo['native']))[:,0]),ae(hi['erase'])-ae(hi['rescue_oriented']),ae(hi['native'])-ae(hi['ad_target'])]+[ae(hi['ad_'+k])-ae(hi['ad_target']) for k in arms if k!='target']
   rootmat.append(np.stack(measures,1))
  mat=np.mean(rootmat,0);rng=np.random.default_rng(64197);sm=[]
  for group in ['A','B']:
   a=mat[d['g']==group];v=np.stack([a[rng.integers(len(a),size=(64,1024))].mean(1) for _ in range(32)]).reshape(-1,a.shape[1]);sm.append(v)
  vs=np.mean(sm,0);mu=vs.mean(0);se=vs.std(0);thr=np.r_[.10,.10,.10,np.full(mat.shape[1]-3,.02)]
  results.append(dict(rank=r,measures=['native_signal','recovery','native_forecast_gain']+['gain_over_'+k for k in arms if k!='target'],cal_mean=mu,projected_root_se=se,joint_power_estimable_subset=((vs-2.2414*se)>thr).all(1).mean(),note='Calibration covers listed continuous contrasts. Fixed-24 paired-block and exact null/coverage gates require their specific populations; full joint power is unidentifiable from the mixed calibration sample.'))
 write(ROOT/'fit/calibration_precision.json',results)
 files=list((ROOT/'src').glob('*.py'))+list((ROOT/'fit').glob('*'))+list((ROOT/'data').glob('*.npz'))+[ROOT/'protocol.json',ROOT/'run']
 receipt=dict(protocol=pid,utc=datetime.now(timezone.utc).isoformat(),purpose='all fits locked before final scoring',final_run_nonce=token(pid,'only-confirmatory-run',os.urandom(16).hex()),sha256={str(p.relative_to(ROOT)):sha(p) for p in sorted(files)},source_sha256=plan['E0_integrity']['checkpoints_sha256_by_seed'],environment=dict(python=platform.python_version(),numpy=np.__version__,torch=torch.__version__,cpu_threads=1))
 write(ROOT/'freeze.json',receipt)
if __name__=='__main__':freeze()

