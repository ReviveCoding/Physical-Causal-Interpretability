import time
import numpy as np,pandas as pd,torch,joblib
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from pci3_io import BASE,RES,save,ci
from physics_core import BANKS,sim,dataset,observable,losses,solve
from field_models import boost
from models import encode,read,proj
from hybrid import encode_input

def gather(role,panel,n,bundles):
    d=dataset(role,panel,n);cur0=[];cur1=[];arrays=[];tick=time.process_time()
    pars=BANKS[0][:1096]
    for i in range(n):
        v=observable(d,i);cur,st=sim(pars,v["cmd"]);fit,mis=losses(cur,st,pars,v,"long")
        ans,_,maps=solve(pars,cur,st,v,fit,14,mis,True)
        for j,(b,h,start,end,physical) in enumerate(maps):
            cur0.append(b);cur1.append(h)
            m=v["mask"];res=[np.mean(np.where(m,(pred[:16]-v["obs"][k])**2,0))/max(m.mean(),1e-6) for k,pred in enumerate([b,cur[np.argmin(fit[1])]])]
            # The second fit residual is observational. The target-only curve is never observed.
            arrays.append(np.r_[physical,ans[j,:3],mis,res,start,end,np.eye(3)[v["axis"][j]],v["cmd"][-1],v["mask"].mean()])
    phys_cpu=time.process_time()-tick;tick=time.process_time()
    cmd=np.repeat(d["cmd"],2,axis=0);b=encode_input(cmd,np.stack(cur0));h=encode_input(cmd,np.stack(cur1))
    a=d["axis"].ravel();other=d["axis"][:,::-1].ravel();pred=[]
    for bundle in bundles:
        z0=encode(bundle["model"],b);z1=encode(bundle["model"],h);v=z1-z0;y0=read(bundle["model"],z0)
        pred.append(np.stack([read(bundle["model"],z1)-y0,read(bundle["model"],z0+proj(v,bundle["U"][a]))-y0,
                              read(bundle["model"],z0+proj(v,bundle["U"][other]))-y0],axis=1))
    nn=np.mean(pred,axis=0);x=np.column_stack([arrays,nn])
    np.savez_compressed(RES/f"readout_{role}_{panel}.npz",x=x,truth=d["truth"],ids=d["ids"],axis=d["axis"])
    return x,d["truth"].ravel(),phys_cpu,time.process_time()-tick

def main():
    torch.set_num_threads(1);bundles=[joblib.load(BASE/f"models/main_{s}.pkl") for s in [17,43,97]]
    x=[];y=[];tim=[]
    for p in ["T1","T4","continuous","law_shift"]:
        a,b,t,u=gather("hybrid_fit",p,144,bundles);x.append(a);y.append(b);tim.append(["fit",p,t,u])
    x=np.vstack(x);dy=np.concatenate(y)-x[:,0];tick=time.process_time()
    ridge=make_pipeline(StandardScaler(),Ridge(alpha=32)).fit(x,dy);tree=boost().fit(x,dy)
    fit_cpu=time.process_time()-tick;joblib.dump((ridge,tree),RES/"readout_models.joblib",compress=3)
    rows=[];comp=[]
    for p in ["T1","T2","T3","T4","continuous","law_shift"]:
        a,b,t,u=gather("hybrid_test",p,192,bundles);tick=time.process_time()
        pred={"physical":a[:,0],"full":a[:,-3],"axis":a[:,-2],"wrong_axis":a[:,-1],
              "physical_ridge":a[:,0]+ridge.predict(a),"physical_residual":a[:,0]+tree.predict(a)}
        overhead=time.process_time()-tick;tim.append(["test",p,t,u])
        ref=np.load(RES/f"readout_hybrid_test_{p}.npz");axis=ref["axis"];w=np.zeros_like(axis,float)
        for i in range(3):
            for j in range(3):
                if i!=j:
                    m=(axis==i)&(axis[:,::-1]==j);w[m]=len(axis)/(6*m.sum())
        err={n:(abs(v-b).reshape(w.shape)*w).sum(1) for n,v in pred.items()}
        for n,e in err.items():
            rows.append(dict(panel=p,method=n,mae=e.mean(),roots=len(w),residual_score_s=overhead))
            for r in ["physical","axis","full"]:
                if r!=n:
                    v=e-err[r];lo,hi=ci(v);comp.append(dict(panel=p,method=n,ref=r,diff=v.mean(),lo=lo,hi=hi))
        np.savez_compressed(RES/f"readout_predictions_{p}.npz",**{n:v.reshape(w.shape) for n,v in pred.items()})
    pd.DataFrame(rows).to_csv(RES/"readout_metrics.csv",index=False);pd.DataFrame(comp).to_csv(RES/"readout_contrasts.csv",index=False)
    pd.DataFrame(tim,columns=["role","panel","physics_cpu_s","neural_cpu_s"]).to_csv(RES/"readout_cost.csv",index=False)
    save(RES/"readout_fit.json",{"residual_model_fit_cpu_seconds":fit_cpu,"fit_roots":4*144,"test_roots":6*192})
if __name__=="__main__":main()
