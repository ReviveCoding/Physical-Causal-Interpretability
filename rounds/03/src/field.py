import argparse, json,time
import joblib,numpy as np,pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from pci3_io import BASE,V2,DATA,RES,save,sha
from field_models import features,boost,weights,wquant,ci as cluster_ci

SITES=["caltech","jpl","office_01"]
DAY=86400
def load_data(site):
    f=np.load(DATA/(site+".npz"),allow_pickle=False);x=f["X"];mask=f["mask"];e=f["extra"];sid=f["sid"];t=f["time"]
    X,cap,raw,taper,s=features(x,mask)
    age,instant,prior=e[:,:3].T
    extra=np.column_stack([age,instant,prior,instant-prior,instant-raw,taper-raw,
              np.sum(mask,axis=1),np.max(x[:,:9],axis=1)-np.min(x[:,:9],axis=1)])
    if site!="uk_v3":extra=np.column_stack([extra,e[:,3:]])
    reg=np.select([s["restart_history"],s["pilot_up"]|s["pilot_down"],s["low"],s["stable_taper"]],
                  ["restart","pilot_change","low","declining"],"other_active")
    met=pd.DataFrame(dict(session=f["meta_sid"],device=f["meta_dev"],start=f["meta_start"],
             end=pd.Series(t+300).groupby(sid).max().to_numpy(),old=f["meta_old"] if "meta_old" in f else False))
    xx=np.nan_to_num(x[:,9:],nan=-1000.)
    used=((xx[:,-3:]-x[:,5:8]>.5).sum(1)>=2)&(x[:,8]-x[:,7]>=-.5)
    return dict(meta=met,x=X,rich=np.column_stack([X,extra]),extra=e,cap=cap,raw=raw,taper=taper,
                adaptive=np.where(used,raw,cap),y=f["Y"].astype(float),time=t,session=f["meta_sid"][sid],
                device=f["meta_dev"][sid],regime=reg)

def subset(d,ids):return {k:v[np.isin(d["session"],ids)] for k,v in d.items() if k!="meta"}
def combine(parts):return {k:np.concatenate([p[k] for p in parts]) for k in parts[0]}
def fit_legacy(fit,cal):
    x=fit["x"];y=fit["y"];w=weights(fit["session"])
    linear=make_pipeline(StandardScaler(),Ridge(alpha=12)).fit(x,y,standardscaler__sample_weight=w,ridge__sample_weight=w)
    direct=boost().fit(x,y,sample_weight=w);r=boost().fit(x,y-fit["cap"],sample_weight=w)
    z=np.maximum(0,cal["cap"]+r.predict(cal["x"]));g=boost(True).fit(np.c_[cal["x"],z-cal["cap"]],abs(cal["cap"]-cal["y"])-abs(z-cal["y"]),sample_weight=weights(cal["session"]))
    return linear,direct,r,g
def apply_legacy(mod,d):
    x=d["x"];cap=d["cap"];m,t,r,g=mod;corr=np.maximum(0,cap+r.predict(x));gate=g.predict(np.c_[x,corr-cap])>0
    return dict(raw=d["raw"],clipped=cap,taper=d["taper"],ridge=np.maximum(0,m.predict(x)),direct=np.maximum(0,t.predict(x)),
                residual=corr,gate=np.where(gate,corr,cap))
def mae(d,p):
    return float(np.average(abs(p-d["y"]),weights=weights(d["session"])))
def conditional_features(fit):
    x=fit["rich"];wt=weights(fit["session"]);y=fit["y"];res=y-fit["taper"];isdrop=y<=fit["raw"]-2
    binary=HistGradientBoostingClassifier(max_iter=90,max_leaf_nodes=10,learning_rate=.075,l2_regularization=4,min_samples_leaf=40,early_stopping=False,random_state=74).fit(x,isdrop,sample_weight=wt)
    models=[boost().fit(x,res,sample_weight=wt)]
    for take in (isdrop,~isdrop):models.append(boost().fit(x[take],res[take],sample_weight=wt[take]))
    return binary,*models
def uk_models(d,mod):
    b,s,a,c=mod;x=d["rich"];base=d["taper"]
    prob=b.predict_proba(x)[:,1];down=a.predict(x);other=c.predict(x)
    return dict(rich_residual=np.maximum(0,base+s.predict(x)),two_expected=np.maximum(0,base+prob*down+(1-prob)*other),
                two_median=np.maximum(0,base+np.where(prob>.5,down,other)))
def score(site,mode,d,pred,refs):
    y=d["y"];ses=d["session"];fullw=weights(ses);reg=d["regime"];rows=[];contrasts=[]
    df=pd.DataFrame({k:d[k] for k in ["session","device","time","regime","y"]})
    assert all(np.isfinite(v).all() for v in pred.values())
    for name,v in pred.items(): df[name]=v
    df.to_csv(RES/f"field_rows_{site}_{mode}.csv.gz",index=False)
    for r in ["all","restart","pilot_change","low","declining","other_active"]:
        m=np.ones(len(y),bool) if r=="all" else reg==r
        if not m.any():continue
        w=fullw[m];wsub=weights(ses[m])
        for name,v in pred.items():
            e=v[m]-y[m];ae=abs(e)
            rows.append(dict(site=site,mode=mode,regime=r,method=name,sessions=len(set(ses[m])),devices=len(set(d["device"][m])),
                   windows=int(m.sum()),mae=np.average(ae,weights=wsub),bias=np.average(e,weights=wsub),large=np.average(ae>=2,weights=wsub),
                   over_pos=np.average(np.maximum(e,0),weights=wsub),under_abs=np.average(np.maximum(-e,0),weights=wsub),
                   p95=wquant(ae,wsub,.95),contrib=np.dot(w,ae)/fullw.sum()))
    for ref in refs:
        for name,v in pred.items():
            if name==ref:continue
            for metric in ["mae","large"]:
                a,b=abs(v-y),abs(pred[ref]-y)
                if metric=="large":a=(a>=2).astype(float);b=(b>=2).astype(float)
                z=pd.DataFrame(dict(s=ses,v=a-b,t=d["time"],dev=d["device"])).groupby("s").agg(dict(v="mean",t="min",dev="first"))
                groups=[z.index,z.t//(7*DAY),z.dev]
                ints=[cluster_ci(z.v.to_numpy(),np.array(g),seed=331) for g in groups]
                contrasts.append(dict(site=site,mode=mode,method=name,ref=ref,metric=metric,delta=z.v.mean(),
                                  **{k:v for k,v in zip(["s_lo","s_hi","w_lo","w_hi","d_lo","d_hi"],np.array(ints,dtype=object).ravel())}))
    return rows,contrasts

def uk():
    d=load_data("uk_v3");m=d["meta"];old=np.load(V2/"data/crowdcharge_derived.npz")
    assert not set(m.session)&set(old["meta_sid"])
    prior=set(old["meta_dev"]);held=m.device.map(lambda x:int(sha("pci3_uk_unit|"+x)[:12],16)%5==0)
    stamp=lambda x:pd.Timestamp(x,tz="UTC").timestamp()
    fit=m.loc[(~held)&(m.end<stamp("2018-03-01")),"session"];cal=m.loc[(~held)&(m.start>=stamp("2018-03-08"))&(m.end<stamp("2018-06-24")),"session"]
    assert not set(fit)&set(cal)
    f,c=subset(d,fit),subset(d,cal)
    basic=fit_legacy(f,c);models=conditional_features(f);testcal=uk_models(c,models)
    options=[(mae(c,(1-a)*c["taper"]+a*testcal[k]),k,a) for k in ["two_expected","two_median"] for a in [0,.25,.5,.75,1]]
    _,kind,alpha=min(options)
    joblib.dump((basic,models,kind,alpha),RES/"uk_models.joblib",compress=3)
    frozen=joblib.load(V2/"results/uk_predictor_frozen.joblib")
    if isinstance(frozen,dict):frozen=frozen.get("models",frozen)
    seen_unit=set(m[m.session.isin(list(fit)+list(cal))].device)
    dates=m.start>=stamp("2018-07-01")
    splits={"fit":list(fit),"cal":list(cal),"two_component":kind,"share":alpha};rows=[];contr=[]
    for tag,mask in [("later_seen", dates&m.device.isin(seen_unit)),("held_device_later",dates&held),("never_seen_in_v2_held",dates&held&~m.device.isin(prior))]:
        ids=m.loc[mask,"session"];splits[tag]=list(ids)
        if not len(ids):continue
        z=subset(d,ids);pred=apply_legacy(basic,z);pred.update(uk_models(z,models))
        pred["two_selected"]=(1-alpha)*z["taper"]+alpha*pred[kind]
        prev=apply_legacy(frozen,z)
        for key in ["ridge","direct","residual","gate"]:pred["frozen_US_"+key]=prev[key]
        a,b=score("uk",tag,z,pred,["taper","rich_residual"]);rows+=a;contr+=b
    pd.DataFrame(rows).to_csv(RES/"uk_metrics.csv",index=False);pd.DataFrame(contr).to_csv(RES/"uk_contrasts.csv",index=False)
    save(RES/"uk_split.json",splits)

def cap_lag(d,j):return np.minimum(d["raw"],d["extra"][:,3+j]).clip(0)
def reliability(f,c,j):
    cap=cap_lag(f,j);gain=abs(cap-f["y"])-abs(f["raw"]-f["y"])
    model=boost(True).fit(f["rich"],gain,sample_weight=weights(f["session"]))
    p=model.predict(c["rich"]);base=cap_lag(c,j)
    opts=[(mae(c,np.where(p>thr,c["raw"],base)),thr) for thr in [-.15,-.05,0,.05,.15]]
    return model,min(opts)[1]
def us():
    allsites={s:load_data(s) for s in SITES};rows=[];contr=[];sp={}
    for target in SITES:
        raw=allsites[target];m=raw["meta"];news=m[~m.old].sort_values(["start","session"])
        nt=max(1,int(np.ceil(.30*len(news))));original=news.iloc[-nt:];others=[s for s in SITES if s!=target]
        source_available=lambda t: max(int((allsites[s]["meta"].end<t-7*DAY).sum()) for s in others)
        scenarios=[("later_same",[target],original)]
        if source_available(original.start.min())>=12:
            scenarios.append(("held_site",others,original))
        else:
            start=next(t for t in original.start if source_available(t)>=60)
            supported=original[original.start>=start]
            scenarios.extend([("later_common_support",[target],supported),("held_site_common_support",others,supported)])
            sp[target+"_calendar_gap"]={"registered_start":float(original.start.min()),"supported_start":float(start),
                "registered_test_sessions":len(original),"supported_test_sessions":len(supported)}
        for mode,src,te in scenarios:
            cut=te.start.min()-7*DAY;z=subset(raw,te.session)
            fs=[];cs=[];split={}
            for site in src:
                a=allsites[site];meta=a["meta"];m1=meta[meta.end<cut].sort_values(["start","session"])
                if len(m1)<12:continue
                j=int(.8*len(m1));boundary=m1.start.iloc[j];t=m1[m1.end<boundary].session;v=m1.iloc[j:].session
                fs.append(subset(a,t));cs.append(subset(a,v));split[site]={"fit":list(t),"cal":list(v)}
            f,c=combine(fs),combine(cs);assert not set(z["session"])&(set(f["session"])|set(c["session"]))
            base=fit_legacy(f,c);pred=apply_legacy(base,z);pred["adaptive_cap"]=z["adaptive"]
            lag=min(range(5),key=lambda j:mae(c,cap_lag(c,j)));pred["lag_only"]=cap_lag(z,lag)
            choices={}
            for lab,j in [("trust",0),("lag_trust",lag)]:
                model,thr=reliability(f,c,j);pred[lab]=np.where(model.predict(z["rich"])>thr,z["raw"],cap_lag(z,j));choices[lab]=(model,thr)
            joblib.dump((base,lag,choices),RES/f"us_model_{target}_{mode}.joblib",compress=3)
            a,b=score(target,mode,z,pred,["clipped","raw","adaptive_cap"]);rows+=a;contr+=b
            sp[target+"_"+mode]=dict(sources=split,test=list(te.session),test_first=te.start.min(),deadline=cut,lag_seconds=[0,30,60,120,300][lag])
    pd.DataFrame(rows).to_csv(RES/"us_metrics.csv",index=False);pd.DataFrame(contr).to_csv(RES/"us_contrasts.csv",index=False);save(RES/"us_splits.json",sp)

def lag_control():
    rng=np.random.default_rng(86481);rows=[]
    for site,network,actuator in [("short",8,22),("medium",25,65),("long",50,130)]:
        chunks=[]
        for i in range(120):
            issue=np.arange(-600,3600,300);v=rng.choice([6.,12.,20.,28.,32.],len(issue))
            recv=issue+np.maximum(1,rng.normal(network,2,len(issue))).astype(int)
            applied=recv+np.maximum(1,rng.normal(actuator,3,len(issue))).astype(int)
            q=np.arange(0,3300,10);accept=rng.choice([16.,24.,40.])
            pred=lambda t:np.minimum(v[(np.searchsorted(t,q,side="right")-1).clip(0)],accept)
            y=pred(applied)+rng.normal(0,.18,len(q))
            candidates=np.stack([pred(issue+d) for d in range(0,241,5)],1)
            chunks.append((candidates,y,pred(recv),pred(applied),np.median(applied-issue)))
        fit=chunks[:60];test=chunks[60:];grid=np.arange(0,241,5)
        j=np.mean([np.mean(abs(a-y[:,None]),axis=0) for a,y,_,_,_ in fit],axis=0).argmin()
        for a,y,r,p,total in test:
            rows.append(dict(site=site,fitted_seconds=int(grid[j]),true_total_median=total,issue0=np.mean(abs(a[:,0]-y)),
                         issued_shifted=np.mean(abs(a[:,j]-y)),received=np.mean(abs(r-y)),applied=np.mean(abs(p-y))))
    pd.DataFrame(rows).to_csv(RES/"simulated_command_timing.csv",index=False)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("part",choices=["us","uk","lag"]);part=p.parse_args().part
    {"uk":uk,"us":us,"lag":lag_control}[part]()
