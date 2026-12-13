from net6 import *
from score import S
import pandas as pd
from datetime import datetime,timezone
def main():
 freeze=json.loads((ROOT/'freeze.json').read_text())
 for k,h in freeze['sha256'].items():assert sha(ROOT/k)==h,k
 rank=json.loads((ROOT/'fit/selection.json').read_text())['rank'];gates=pd.DataFrame(json.loads((ROOT/'results/decisions.json').read_text()));summary={};traj={};checks={}
 for r in [1,rank]:
  per=[];raw=[]
  for g in ['A','B']:
   d=load('final_'+g);x,y,mask=dataset(d,32);recalc=[];measured=[]
   for seed in S:
    m=model(seed);eng=joblib.load(ROOT/'fit'/f'axis_{seed}.pkl')['erm'][r];j=eng['site'];U=eng['bases']['P'];a=eng['adapters']['target'];obs=tt(x.reshape(-1,9,3))
    with torch.no_grad():
     native=np.concatenate([(m.out(m.encode(v))*32).numpy() for v in obs.split(512)]).reshape(y.shape)
     v,z=get(m,x);q=z[:,:,j];b=features(x,mask);W,bias=a[5:7];dx=2*a[4]*np.tanh(((feat(b,q,a[0])-a[2])/a[3])@W+bias);pred=edit(m,v,j,dx@a[1].T)
    arc=np.load(ROOT/'results/rows'/f'{g}_base_32_{seed}_{r}.npz');assert np.max(abs(arc['native']-native))<=1e-4 and np.max(abs(arc['ad_target']-pred))<=1e-4
    recalc.append((abs(native-y)-abs(pred-y)).mean(1));measured.append([abs(native-y).mean(),abs(pred-y).mean(),abs(np.diff(native)-np.diff(y)).mean()])
   per.append(np.mean(recalc,0));raw.append(np.mean(measured,0))
  direct=np.mean(per);gate=gates[(gates['rank']==r)&(gates.metric=='hard_gain_vs_intact')].iloc[0];assert abs(gate['mean']-direct)<=1e-5
  rng=np.random.default_rng(90315);bs=np.array([np.mean([v[rng.integers(len(v),size=len(v))].mean() for v in per]) for i in range(3500)])
  assert abs(gate.lcb-np.quantile(bs,.0125))<.005
  summary[r]={'recomputed_native_target_effect_MAE':np.mean(raw,0),'recomputed_gain':direct,'M_pass':bool(gates[(gates['rank']==r)&(gates.family=='M')].passed.all()),'G_pass':bool(gates[(gates['rank']==r)&(gates.family=='G')].passed.all())}
 cal=load('calibration')
 for s in S:
  m=model(s);rep=model(s,'init');rep.load_state_dict(torch.load(ROOT/'fit'/f'trajectory_{s}_true_200.pt',weights_only=True));ds=[]
  for u in [8,32,24,cal['u']]:
   x=tt(dataset(cal,u)[0].reshape(-1,9,3))
   ds.extend([((m.out(m.encode(x0))-rep.out(rep.encode(x0))).abs().max()*32).item() for x0 in x.split(512)])
  traj[s]=max(ds);assert max(ds)<=1e-4
 fdir=ROOT/'results/field'
 for site in ['ACN_caltech','ACN_jpl','UK_independent']:
  raw=np.load(fdir/(site+'_observed_at_cut.npz'));current=pd.read_csv(fdir/('uk_metrics.csv' if site.startswith('UK') else 'metrics.csv'));m=current[(current.site==site)&(current['slice']=='all')&(current.track=='observed_at_cut')]
  e=np.mean([abs(raw[f'target{rank}_{s}']-raw['Y']) for s in S],0)
  gain=np.mean([abs(raw[f'native{s}']-raw['Y']) for s in S],0)-e;v=pd.DataFrame(dict(id=raw['session'],gain=gain,e=e)).groupby('id').mean().mean()
  assert abs(v.e-m.loc[m.method.str.startswith(f'target{rank}_'),'mae'].mean())<1e-5
  checks[site]=dict(sessions=len(set(raw['session'])),native_gain=v.gain,target_MAE=v.e)
 # Preserve both observed sign prevalence and a 50:50 orientation-standardized secondary result.
 mix=[]
 for r in [1,rank]:
  for g in ['mixS','mixT']:
   c=dict(np.load(ROOT/'results/rows'/f'{g}_base_32_common.npz'));t=c['y'][:,[1,2]]-c['y'][:,[0]];sg=t[:,0]>0;assert min(sum(sg),sum(~sg))>=128
   for s in S:
    z=dict(np.load(ROOT/'results/rows'/f'{g}_base_32_{s}_{r}.npz'));flag=(np.sign(z['mixed_effect'][:,:,1])==np.sign(t)).all(-1)
    for comp,op,ff in [('ridge',z['mixed_ridge'],z['ad_generic']),('inverse',c['inverse_effect'],c['inverse1096'])]:
     old=(np.sign(op)==np.sign(t)).all(-1);gain=abs(ff[:,3]-c['y'][:,3])-abs(z['ad_target'][:,3]-c['y'][:,3]);net=(flag&~old&(gain>=.1)).astype(float)-(~flag&old&(gain<=-.1)).astype(float)
     mix.append(dict(rank=r,pair=g,seed=s,reference=comp,npos=int(sg.sum()),nneg=int((~sg).sum()),native_frequency_net=net.mean(),equal_sign_weight_net=.5*(net[sg].mean()+net[~sg].mean())))
 pd.DataFrame(mix).to_csv(ROOT/'results/mixed_sign_standardized.csv',index=False)
 write(ROOT/'results/audit.json',dict(verified_frozen_files=len(freeze['sha256']),sha256_protocol=sha(ROOT/'protocol.json'),numerical_recheck=summary,trajectory_all_commands_max_A=traj,field_recheck=checks,remaining_primary_claims=0,prior_unchanged=sha(BASE/'outputs/physical_causal_round5_results/Physical_Causal_All_Results_Through_Round5.zip')==plan['E0_integrity']['archive_sha256'],utc=datetime.now(timezone.utc).isoformat()))
if __name__=='__main__':main()

