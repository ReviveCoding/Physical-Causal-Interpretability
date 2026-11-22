"""Post-score descriptive inspection of low-current history in the fresh Caltech cohort."""
import numpy as np,pandas as pd
from data5 import DATA,RES
def main():
    with np.load(DATA/'acn_caltech.npz') as a,np.load(RES/'field_predictions_caltech_fresh_observed.npz') as z:
        X=a['X'];valid=a['mask'];sid=a['meta_sid'][a['sid']]
        assert np.array_equal(sid,z['session'])
        last=np.zeros(len(sid))
        for j in range(8):last=np.where(valid[:,j],X[:,9+j],last)
        good=valid.any(1); low=(last<=.5)&(X[:,8]>=8)&good
        candidate=np.mean([abs(z['SharedSwap'+str(s)]-z['y']) for s in (17,43,97)],0);baseline=abs(z['taper']-z['y']);gap=candidate-baseline;records=[]
        for name,mask in [('recent_meter_at_most_0.5A_pilot_at_least_8A',low),('all_remaining_windows',~low)]:
            records.append(dict(slice=name,windows=mask.sum(),sessions=len(np.unique(sid[mask])),candidate_window_MAE=candidate[mask].mean(),taper_window_MAE=baseline[mask].mean(),share_of_window_absolute_error_gap=gap[mask].sum()/gap.sum()))
        pd.DataFrame(records).to_csv(RES/'field_low_current_descriptive.csv',index=False)
if __name__=='__main__':main()
