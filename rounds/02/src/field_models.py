import json, math
import numpy as np, pandas as pd, joblib
from sklearn.ensemble import HistGradientBoostingRegressor as Boost
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from followup_io import DATA,RES,save,hashed
SITES=['caltech','jpl','office_01']
NAMES=['persist','raw_persist','taper','ridge','direct','residual','gate']

def features(v,m):
    p=v[:,:9];current=v[:,9:].copy()
    usable=m&np.isfinite(current);last=np.zeros(len(v))
    for j in range(8):
        last=np.where(usable[:,j],current[:,j],last);current[:,j]=last
    d=p[:,8]-p[:,7];h=current[:,-1];hold=np.minimum(h,p[:,-1]).clip(0)
    stable=np.ptp(p[:,-4:],axis=1)<=.5
    taper=stable&usable[:,-3:].all(1)&(current[:,-3]>=current[:,-2])&(current[:,-2]>=h)&(current[:,-3]>0)
    trend=np.where(taper,np.minimum(p[:,-1],h*np.sqrt(h/np.maximum(current[:,-3],1e-5))),hold)
    recentlow=(current[:,-3:-1]<=1).any(1)
    x=np.column_stack([p,current,usable.astype(float),d,h,hold,trend,p[:,-1]-h,h-current[:,-2],h-current[:,-3],current.std(1),np.ptp(p,axis=1),recentlow])
    slices={'all':np.ones(len(v),bool),'low':h<=1,'restart_history':recentlow&(h>1),'pilot_up':d>.5,'pilot_down':d<-.5,'stable_taper':taper,'other':(h>1)&~recentlow&(abs(d)<=.5)&~taper}
    return x,hold,h,trend,slices

def read_site(s):
    a=np.load(DATA/(s+'.npz'));meta=pd.DataFrame(json.loads((DATA/(s+'_sessions.json')).read_text()))
    idx=a['sid'];f,h,raw,taper,sl=features(a['X'],a['mask'])
    return dict(meta=meta,x=f,hold=h,raw=raw,taper=taper,y=a['Y'],time=a['time'],sid=meta.session.to_numpy()[idx],device=meta.device.to_numpy()[idx],start=meta.start.to_numpy()[idx],end=meta['last'].to_numpy()[idx],sl=sl)

def join(cache,pairs):
    keys=('x','hold','y','sid','time','end')
    return {k:np.concatenate([cache[s][k][ix] for s,ix in pairs]) for k in keys}

def weights(sid):
    _,inv,n=np.unique(sid,return_inverse=True,return_counts=True)
    w=1/n[inv]
    return w/w.mean()

def boost(gate=False):
    return Boost(loss='squared_error' if gate else 'absolute_error',learning_rate=.08,max_iter=65 if gate else 100,max_leaf_nodes=7 if gate else 12,min_samples_leaf=32,l2_regularization=3,early_stopping=False,random_state=29)

def fit_sources(cache,sources,before):
    first=[];cal=[];split={}
    for s in sources:
        z=cache[s];m=z['meta'].sort_values(['start','session'])
        m=m[m['last']<before]
        if len(m)<12:continue
        j=max(4,int(.8*len(m)))
        cut=float(m.iloc[j].start);fitset=m.loc[m['last']<cut,'session'].tolist();cset=m.iloc[j:].session.tolist()
        first.append((s,np.isin(z['sid'],fitset)));cal.append((s,np.isin(z['sid'],cset)))
        split[s]=dict(fit=fitset,cal=cset)
    fit,dev=join(cache,first),join(cache,cal)
    assert not set(fit['sid'])&set(dev['sid'])
    w=weights(fit['sid']);v=weights(dev['sid'])
    ridge=make_pipeline(StandardScaler(),Ridge(alpha=12)).fit(fit['x'],fit['y'],standardscaler__sample_weight=w,ridge__sample_weight=w)
    direct=boost().fit(fit['x'],fit['y'],sample_weight=w)
    res=boost().fit(fit['x'],fit['y']-fit['hold'],sample_weight=w)
    corr=np.maximum(0,dev['hold']+res.predict(dev['x']))
    gain=abs(dev['hold']-dev['y'])-abs(corr-dev['y'])
    gate=boost(True).fit(np.column_stack([dev['x'],corr-dev['hold']]),gain,sample_weight=v)
    return (ridge,direct,res,gate),split

def preds(models,d,mask):
    x=d['x'][mask];hold=d['hold'][mask];ridge,direct,res,gate=models
    corr=np.maximum(0,hold+res.predict(x))
    use=gate.predict(np.column_stack([x,corr-hold]))>0
    return np.column_stack([hold,d['raw'][mask],d['taper'][mask],np.maximum(0,ridge.predict(x)),np.maximum(0,direct.predict(x)),corr,np.where(use,corr,hold)]),use

def ci(pair,group,seed=71):
    group=np.asarray(group)
    _,ic=np.unique(group,return_inverse=True);nc=np.bincount(ic);tot=np.bincount(ic,weights=pair)
    if len(tot)<2:return [None,None]
    rng=np.random.default_rng(seed);bs=[]
    for _ in range(40):
        idx=rng.integers(len(nc),size=(100,len(nc)))
        bs.extend(tot[idx].sum(1)/nc[idx].sum(1))
    return np.quantile(bs,[.025,.975]).tolist()

def wquant(a,w,q):
    idx=np.argsort(a);return float(np.interp(q,np.cumsum(w[idx])/w.sum(),a[idx]))

def evaluate(site,mode,d,mask,pred,used,results,pairrows):
    sessions=d['sid'][mask];dev=d['device'][mask];y=d['y'][mask];t=d['time'][mask]
    window=pd.DataFrame(dict(session=sessions,device=dev,time=t,y=y,gate_used=used))
    for j,m in enumerate(NAMES):window[m]=pred[:,j]
    for k,v in d['sl'].items():window['slice_'+k]=v[mask]
    window.to_csv(RES/f'field_{site}_{mode}_windows.csv.gz',index=False)
    for k in d['sl']:
        keep=d['sl'][k][mask]
        if not keep.any():continue
        ses=sessions[keep];w=weights(ses);e=pred[keep]-y[keep,None]
        for j,m in enumerate(NAMES):
            a=abs(e[:,j])
            results.append(dict(site=site,mode=mode,regime=k,method=m,sessions=len(np.unique(ses)),windows=len(ses),mae=np.average(a,weights=w),bias=np.average(e[:,j],weights=w),large=np.average(a>=2,weights=w),p95=wquant(a,w,.95)))
    for ref in ['persist','taper']:
        for met in ['mae','large','bias']:
            e=pred-y[:,None];loss=abs(e) if met=='mae' else (abs(e)>=2).astype(float) if met=='large' else e
            for j,m in enumerate(NAMES):
                if m==ref:continue
                g=pd.DataFrame(dict(s=sessions,t=t,d=dev,gain=loss[:,j]-loss[:,NAMES.index(ref)])).groupby('s').agg({'t':'min','d':'first','gain':'mean'})
                mean=g.gain.mean();sc=ci(g.gain.to_numpy(),g.index);wc=ci(g.gain.to_numpy(),np.floor(g.t/(86400*7)).to_numpy());dc=ci(g.gain.to_numpy(),g.d)
                pairrows.append(dict(site=site,mode=mode,method=m,comparison=ref,metric=met,delta=mean,session_lo=sc[0],session_hi=sc[1],week_lo=wc[0],week_hi=wc[1],device_lo=dc[0],device_hi=dc[1]))

def main():
    cache={s:read_site(s) for s in SITES};metrics=[];paired=[];splits={}
    for target in SITES:
        z=cache[target]
        meta=z['meta'].sort_values(['start','session'])
        ts=meta.iloc[-math.ceil(len(meta)*.25):];idx=np.isin(z['sid'],ts.session)
        before=float(ts.start.min())-7*86400
        for mode,sources in [('later_same_site',[target]),('held_out_site',[x for x in SITES if x!=target])]:
            models,sp=fit_sources(cache,sources,before)
            assert all(not(set(ts.session)&set(items['fit']+items['cal'])) for items in sp.values())
            predictions,used=preds(models,z,idx)
            key=target+'_'+mode;splits[key]={'train':sp,'test':list(ts.session),'first_test_utc':pd.to_datetime(ts.start.min(),unit='s',utc=True).isoformat(),'train_deadline_utc':pd.to_datetime(before,unit='s',utc=True).isoformat(),'gate_used':float(used.mean())}
            joblib.dump(models,RES/(key+'.joblib'),compress=3)
            evaluate(target,mode,z,idx,predictions,used,metrics,paired)
    save('field_splits.json',splits)
    pd.DataFrame(metrics).to_csv(RES/'field_metrics.csv',index=False)
    pd.DataFrame(paired).to_csv(RES/'field_paired.csv',index=False)
    print(pd.DataFrame(metrics).query('regime=="all"').pivot(index=['site','mode'],columns='method',values='mae').round(4),flush=True)
if __name__=='__main__':main()
