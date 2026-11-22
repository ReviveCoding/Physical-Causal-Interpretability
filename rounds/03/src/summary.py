import itertools,json,math
from pathlib import Path
import numpy as np,pandas as pd
from scipy.stats import beta
from pci3_io import RES,save,ci

CAL=["T1","T4","continuous","law_shift"]
TEST=["T1","T2","T3","T4","continuous","law_shift"]
def loadset(role,panels):
    files=[np.load(RES/f"physics_{role}_{p}.npz",allow_pickle=False) for p in panels]
    return {k:np.concatenate([f[k] for f in files]) for k in files[0].files}
def conformal(v):
    return float(np.sort(v)[min(len(v)-1,math.ceil(.95*(len(v)+1))-1)])
def margins(arr,y):
    return np.maximum.reduce([arr[:,:,1]-y,y-arr[:,:,2],np.zeros_like(y)]).max(1)
def confidence(arr):
    return abs(arr[:,:,0])/(.10+(arr[:,:,2]-arr[:,:,1])/2)
def signs(y):return np.where(abs(y)<1e-8,0,np.sign(y))
def riskfit(arr,y):
    score=confidence(arr).ravel();right=(signs(arr[:,:,0])==signs(y)).ravel()
    options=[]
    for t in np.unique(np.quantile(score,np.linspace(0,1,101))):
        keep=(score>=t)&(score>1e-9);n=int(keep.sum());err=int((~right[keep]).sum())
        if n<25:continue
        upper=1. if err==n else float(beta.ppf(.95,err+1,n-err))
        if upper<=.05:options.append((float(t),n,err,upper))
    return min(options) if options else (1e12,0,0,1.)
def weights(ax):
    w=np.zeros_like(ax,float);cells=[]
    for a,b in itertools.permutations(range(3),2):
        m=(ax==a)&(ax[:,::-1]==b)
        if m.any():cells.append(m)
    for m in cells:w[m]=len(ax)/(len(cells)*m.sum())
    return w
def empirical_curve(arr,y):
    c=confidence(arr).ravel();ok=(signs(arr[:,:,0])==signs(y)).ravel()
    o=np.argsort(-c,kind="stable");n=np.arange(1,len(c)+1);bad=(~ok[o]).cumsum()
    end=np.r_[c[o][1:]!=c[o][:-1],True]&(c[o]>1e-9)&(n>=25)
    return [{"error_budget":q,"observed_max_call_fraction":float(np.max(n[end&(bad/n<=q)],initial=0)/len(c))}
            for q in [.01,.025,.05,.10]]

def physics():
    cal=loadset("cal",CAL);risk=loadset("risk",CAL)
    assert not set(cal["ids"])&set(risk["ids"])
    names=[k for k in cal if k.startswith(("phys_","query_"))]
    settings={};rows=[];pairs=[];choices=[];curves=[]
    for k in names:
        x=cal[k];miss=margins(x,cal["truth"]);med=float(np.median(x[:,0,3]));outside=x[:,0,3]>med
        q=[conformal(miss[z]) if z.sum()>=20 else conformal(miss) for z in [~outside,outside]]
        threshold,n,w,upper=riskfit(risk[k],risk["truth"])
        settings[k]=dict(pooled=conformal(miss),threshold_misfit=med,bin_low=q[0],bin_high=q[1],
                          sign_threshold=threshold,risk_n=n,risk_err=w,risk_upper=upper)
    save(RES/"physical_calibration.json",settings)
    allids=set(cal["ids"])|set(risk["ids"])
    for panel in TEST+["identity","nuisance","witness","six_equal"]:
        d=loadset("test",TEST if panel=="six_equal" else [panel]);y=d["truth"];ax=d["axis"];w=weights(ax)
        if panel!="six_equal":
            assert not allids&set(d["ids"]);allids.update(d["ids"])
        n=len(y);vectors={}; decisions={}
        for k in names:
            s=settings[k];arr=d[k];point=arr[:,:,0];e=(abs(point-y)*w).sum(axis=1)
            v=confidence(arr)
            if k.startswith("query"):curves.extend([dict(panel=panel,method=k,**z) for z in empirical_curve(arr,y)])
            for typ in ["raw","pooled","stratified"]:
                pad=np.zeros((n,1))
                if typ=="pooled":pad[:]=s["pooled"]
                if typ=="stratified":pad=np.where(arr[:,0,3]>s["threshold_misfit"],s["bin_high"],s["bin_low"])[:,None]
                lo,hi=arr[:,:,1]-pad,arr[:,:,2]+pad
                cover=((lo<=y+1e-8)&(hi>=y-1e-8)).all(1);call=(lo>1e-8)|(hi< -1e-8)
                bad=(np.where(lo>0,1,-1)!=signs(y))&call
                rc=(v>=s["sign_threshold"])&(v>1e-9);rb=(signs(point)!=signs(y))&rc
                if typ=="pooled":
                    vectors[k]=(e,cover.astype(float),call.mean(1),rc.mean(1),rb.mean(1))
                    decisions[k]=(rc,rb)
                rows.append(dict(panel=panel,method=k,interval=typ,roots=n,mae=e.mean(),joint=cover.mean(),
                       width=((hi-lo)*w).sum(1).mean(),signed=call.mean(),wrong_on_signed=bad.sum()/max(1,call.sum()) if call.any() else np.nan,
                       joint_hits=cover.sum(),sign_n=call.sum(),sign_wrong=bad.sum(),risk_n=rc.sum(),risk_wrong=rb.sum(),
                       risk_call=rc.mean(),risk_wrong_on_called=rb.sum()/rc.sum() if rc.any() else np.nan,
                       cost_tokens=0 if k=="query_none" else 1 if k.startswith("query") else np.nan))
        for k in names:
            refs=(["query_history","query_bms","query_random","query_parameter_info","query_none"] if k.startswith("query") else ["phys_bms_base","phys_long"])
            for ref in refs:
                if ref==k:continue
                for m,a,b in zip(["mae","joint","call","risk_call","risk_wrong_all"],vectors[k],vectors[ref]):
                    diff=a-b;l,u=ci(diff,n=1500)
                    pairs.append(dict(panel=panel,method=k,ref=ref,metric=m,delta=diff.mean(),lo=l,hi=u))
        for j,k in enumerate(["random","parameter_info","sign_info"]):
            for h,a in enumerate(["history","bms","high","low"]):
                choices.append(dict(panel=panel,policy=k,action=a,count=int((d["actions"][:,j]==h).sum()),roots=n))
    pd.DataFrame(rows).to_csv(RES/"physics_metrics.csv",index=False);pd.DataFrame(pairs).to_csv(RES/"physics_contrasts.csv",index=False)
    pd.DataFrame(choices).to_csv(RES/"query_actions.csv",index=False);pd.DataFrame(curves).to_csv(RES/"query_risk_curve.csv",index=False)

def acquisition():
    f=pd.concat([pd.read_csv(RES/f"label_metrics_{seed}.csv") for seed in [17,43,97]],ignore_index=True)
    assert len(f)==6*3*2*5*3
    f.groupby(["mode","method"])[["T1","T2","T3","T4","ood","steps"]].mean().to_csv(RES/"label_means.csv")
    g=f.groupby(["mode","method","pool"]).ood.mean().unstack("method");rows=[]
    for mode in ["fixed","online","cold"]:
        for k in g.columns:
            for ref in ["random","diversity","random_blocks"]:
                if k==ref:continue
                vals=g.loc[mode,k]-g.loc[mode,ref];lo,hi=ci(vals)
                rows.append(dict(mode=mode,method=k,ref=ref,diff=vals.mean(),lo=lo,hi=hi,wins=int((vals<0).sum()),pools=len(vals)))
    pd.DataFrame(rows).to_csv(RES/"label_contrasts.csv",index=False)
    f.groupby(["order","method","mode"]).ood.mean().to_csv(RES/"label_by_order.csv")
if __name__=="__main__":
    import sys
    for name in sys.argv[1:] or ["physics","acquisition"]:{"physics":physics,"acquisition":acquisition}[name]()
