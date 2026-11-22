"""Paired sensor contrasts, conditional review yields and six-pool sensitivity checks."""
import itertools
from pci4io import *
from physical_stats import load_samples,sign_eval
def main():
    x=load_samples('test');cal=json.loads((RES/'physics_calibration4.json').read_text());y=x['truth'];out={}
    groups=['T1','T2','T3','T4','continuous','law_shift']
    rng=np.random.default_rng(54771);reps=3000
    ix=np.concatenate([rng.choice(np.flatnonzero(x['panel']==g),(reps,int((x['panel']==g).sum())),replace=True) for g in groups],axis=1)
    measurements={}
    for name in ['history','acceptance','pretaper','pairs_wide']:
        pred=x['obs_'+name];calls,bad=sign_eval(pred,y,cal['obs_'+name]);e=abs(pred[:,:,0]-y).mean(1)
        c=calls.sum(1);w=bad.sum(1)
        measurements[name]=[c[ix].mean(1)/2,w[ix].sum(1)/c[ix].sum(1),e[ix].mean(1)]
    for k in ['acceptance','pretaper','pairs_wide']:
        out[k]={}
        for i,measure in enumerate(['report_fraction','wrong_fraction_among_called','mae']):
            delta=measurements[k][i]-measurements['history'][i];out[k][measure]=np.quantile(delta,[.025,.975]).tolist()
    label=[]
    ds=pd.concat([pd.read_csv(RES/f'label_{s}_{p}.csv') for p in range(6) for s in (17,43)])
    signs=np.array(list(itertools.product([-1,1],repeat=6)))
    for n in [117,351,819]:
        z=ds[ds.budget==n].groupby(['pool','method']).ood.mean().unstack()
        for ref in ['random','random_blocks','diversity','batch_gain']:
            d=(z.batch_gain_diverse-z[ref]).to_numpy();permutation=abs((signs*d).mean(1))
            label.append(dict(budget=n,ref=ref,deltas=d,exact_two_sided_sign_flip=float((permutation>=abs(d.mean())-1e-12).mean()),
                leave_one_pool_out_min=min(np.delete(d,i).mean() for i in range(6)),leave_one_pool_out_max=max(np.delete(d,i).mean() for i in range(6))))
    save_json(RES/'uncertainty_sensitivity.json',dict(sensor_paired_vs_history_stratified95=out,label_pool_sensitivity=label))
if __name__=='__main__':main()
