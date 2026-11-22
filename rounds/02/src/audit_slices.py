import json
from itertools import permutations
import numpy as np,pandas as pd
from scipy.stats import spearmanr
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
import joblib
from followup_io import RES,BASE
from mechanism_data import generate,integrate,PANELS
from models import SEEDS,sel_vectors
from data import setup,realize

def main():
    rows=[]
    for p in PANELS:
        d=generate('test',p,512);f=np.load(RES/('mechanism_'+p+'.npz'))
        assert np.array_equal(d['ids'],f['ids'])
        _,st=integrate(d['q'],d['cap'][:,None],d['gamma'][:,None],d['cmd'][:,None,:])
        crossed=(d['q'][:,:,[0]][:,:,0]<d['q'][:,:,1])&(st[:,:,15]>=d['q'][:,:,1])
        ever=crossed[:,[0,3]].any(1)
        early=((d['q'][:,:,0]<d['q'][:,:,1])&(st[:,:,7]>=d['q'][:,:,1]))[:,[0,3]].any(1)
        for key,mask in [('no_cross',~ever),('cross_any',ever),('cross_first8',early)]:
            if not mask.any():continue
            for style in ['short','long','bms']:
                e=abs(f[style+'_continuous'][mask,:,0]-f['truth'][mask])
                rows.append(dict(panel=p,slice=key,n=int(mask.sum()),style=style,mae=e.mean()))
    pd.DataFrame(rows).to_csv(RES/'mechanism_transition_slices.csv',index=False)
    d=realize(setup('main/discover','T1',2048));out=[]
    for seed in SEEDS:
        b=joblib.load(BASE/'models'/f'main_{seed}.pkl');xo,xi=sel_vectors(b['model'],d,b['U'],b['center'],b['probe'])
        u=np.load(RES/f'acq_utility_{seed}.npz');assert np.array_equal(u['ids'],d['ids'])
        y=u['target'];fold=np.array([int(x[8:16],16)%5 for x in d['ids']])
        for name,x in [('observable',xo),('internal',xi)]:
            pred=np.empty(len(y))
            for k in range(5):
                part=fold==k
                pred[part]=make_pipeline(StandardScaler(),Ridge(alpha=8)).fit(x[~part],y[~part]).predict(x[part])
            out.append(dict(seed=seed,method=name,spearman=float(spearmanr(y,pred).statistic),utility_mean=float(y.mean()),utility_top=float(y[pred>=np.quantile(pred,.8)].mean()),beneficial_share=float((y>0).mean())))
    pd.DataFrame(out).to_csv(RES/'acq_surrogate_diagnostics.csv',index=False)
if __name__=='__main__':main()
