"""Hold the estimator fixed and separate physical, full-neural and projected inputs."""
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from pci3_io import RES, ci
from field_models import boost
from summary import CAL, TEST, weights


def main():
    def load(role,p):
        with np.load(RES/f"readout_{role}_{p}.npz") as a:
            return a["x"],a["truth"],a["axis"]
    X=np.vstack([load("hybrid_fit",p)[0] for p in CAL])
    y=np.concatenate([load("hybrid_fit",p)[1].ravel() for p in CAL])-X[:,0]
    rows=[];pairs=[];models={}
    for model_type in ("ridge","boost"):
        for feature,sl in (("physical_inputs",slice(None,-3)),("plus_full",slice(None,-2)),("all_inputs",slice(None))):
            model=make_pipeline(StandardScaler(),Ridge(alpha=32)) if model_type=="ridge" else boost()
            t=time.process_time();model.fit(X[:,sl],y);models[model_type,feature]=model,sl,time.process_time()-t
    joblib.dump(models,RES/"readout_feature_models.joblib",compress=3)
    for p in TEST:
        x,t,ax=load("hybrid_test",p);w=weights(ax);pred={}
        for model_type in ("ridge","boost"):
            errors={}
            for feature in ("physical_inputs","plus_full","all_inputs"):
                model,sl,fit=models[model_type,feature];tick=time.process_time()
                ph=(x[:,0]+model.predict(x[:,sl])).reshape(t.shape)
                duration=time.process_time()-tick;pred[model_type+"_"+feature]=ph
                errors[feature]=(abs(ph-t)*w).sum(1)
                rows.append(dict(panel=p,model=model_type,inputs=feature,mae=errors[feature].mean(),
                                 fit_cpu_s=fit,predict_cpu_s=duration))
            for a,b in (("all_inputs","physical_inputs"),("plus_full","physical_inputs"),("all_inputs","plus_full")):
                e=errors[a]-errors[b];lo,hi=ci(e)
                pairs.append(dict(panel=p,model=model_type,method=a,reference=b,delta=e.mean(),lo=lo,hi=hi))
        with np.load(RES/f"readout_predictions_{p}.npz") as old:
            np.testing.assert_allclose(old["physical_ridge"],pred["ridge_all_inputs"],atol=1e-8)
            np.testing.assert_allclose(old["physical_residual"],pred["boost_all_inputs"],atol=1e-8)
        np.savez_compressed(RES/f"readout_feature_predictions_{p}.npz",**pred)
    pd.DataFrame(rows).to_csv(RES/"readout_feature_metrics.csv",index=False)
    pd.DataFrame(pairs).to_csv(RES/"readout_feature_contrasts.csv",index=False)


if __name__=="__main__":
    main()
