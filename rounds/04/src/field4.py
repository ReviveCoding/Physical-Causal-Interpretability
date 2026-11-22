"""Fit the UK residual and evaluate the fixed US transition rule on new raw sessions."""
import argparse,joblib
from sklearn.ensemble import HistGradientBoostingRegressor,HistGradientBoostingClassifier
from pci4io import *
import field
from field_models import features,boost,weights
DAY=86400
def uk_matrix(clock):
    with np.load(DATA/f'uk_{clock}.npz') as a:
        x=a['X'];m=a['mask'];e=a['extra'];sid=a['sid'];ts=a['time'];dates=a['meta_start']
        base,cap,raw,taper,_=features(x,m);age,last,prior=e.T
        rich=np.column_stack([base,age,last,prior,last-prior,last-raw,taper-raw,m.sum(1),np.ptp(x[:,:9],axis=1)])
        extended=np.c_[rich,a['trend']]
        dev=a['meta_dev'];ids=a['meta_sid'];end=pd.Series(ts+300).groupby(sid).max().to_numpy()
        held=np.array([int(sha('pci3_uk_unit|'+v)[:12],16)%5==0 for v in dev])
        to=lambda v:pd.Timestamp(v,tz='UTC').timestamp()
        train=(~held)&(end<to('2018-03-01'));cal=(~held)&(dates>=to('2018-03-08'))&(end<to('2018-06-24'))
        seen=set(dev[train|cal]);after=dates>=to('2018-07-01')
        panel=np.select([train,cal,after&held,after&np.isin(dev,list(seen))],['fit','cal','held','seen'],default='unused')[sid]
        f=pd.DataFrame(dict(session=ids[sid],device=dev[sid],time=ts,panel=panel,y=a['Y'],raw=raw,taper=taper,instant=last,age=age))
    return f,base,rich,extended

def evaluate_predictions(f,models,ref,group):
    w=1/(f.groupby('session').session.transform('size')*f.session.nunique())
    er=f[models].sub(f.y,axis=0);mae=er.abs();metrics=[];contrast=[]
    d=f.y<=f.raw-2;pre=f.instant<=f.raw-2 if 'instant' in f else f.down
    for name in models:
        ae=mae[name];e=er[name];part=lambda mask:float(w[mask]@ae[mask])
        ids=np.argsort(ae.to_numpy());j=min(len(ids)-1,np.searchsorted(w.to_numpy()[ids].cumsum(),.95))
        metrics.append(dict(panel=group,method=name,sessions=f.session.nunique(),devices=f.device.nunique(),windows=len(f),
                            mae=w@ae,over=w@e.clip(lower=0),under=w@(-e).clip(lower=0),cost2=w@(e.clip(lower=0)+2*(-e).clip(lower=0)),
                            large_under=w@(e<=-2),large_over=w@(e>=2),p95=float(ae.iloc[ids[j]]),
                            no_marker_drop_contribution=part(d&~pre),other_than_drop_contribution=part(~d),drop_contribution=part(d),
                            high_drop_without_marker=int((d&~pre).sum())))
        sd=(mae[name]-mae[ref]).groupby(f.session).mean();session_info=f.groupby('session').agg(device=('device','first'),time=('time','min')).reindex(sd.index)
        contrast.append(dict(panel=group,method=name,ref=ref,delta=sd.mean(),session_ci=cluster_interval(sd),
                             device_ci=cluster_interval(sd,session_info.device),week_ci=cluster_interval(sd,session_info.time//(7*DAY)),
                             won=int((sd< -1e-6).sum()),lost=int((sd>1e-6).sum()),largest_gain=float((-sd).max()),positive_gain_sum=float((-sd).clip(lower=0).sum())))
    return metrics,contrast

def uk(clock):
    f,base,rich,ext=uk_matrix(clock);tr=f.panel=='fit';ca=f.panel=='cal'
    w=weights(f.session[tr].to_numpy());y=(f.y-f.taper).to_numpy();pred=lambda x:np.maximum(0,f.taper+x)
    frozen=joblib.load(V3/'results/uk_models.joblib')[1][1]
    f['frozen']=pred(frozen.predict(rich));models={}
    all_inputs={'binned':base,'instant_only':np.c_[base,f.instant,f.instant-f.raw],'rich_refit':rich,'trend':ext}
    for name,x in all_inputs.items():
        models[name]=boost().fit(x[tr],y[tr],sample_weight=w);f[name]=pred(models[name].predict(x))
    h=HistGradientBoostingRegressor(loss='quantile',quantile=2/3,max_iter=100,max_leaf_nodes=12,learning_rate=.08,min_samples_leaf=32,l2_regularization=3,early_stopping=False,random_state=29)
    models['asymmetric']=h.fit(ext[tr],y[tr],sample_weight=w);f['asymmetric']=pred(h.predict(ext))
    options=[0,.25,.5,.75,1.]
    objective=lambda a:((f.rich_refit[ca]*(1-a)+f.trend[ca]*a-f.y[ca]).abs()).groupby(f.session[ca]).mean().mean()
    alpha=min(options,key=objective);f['selected']=f.rich_refit*(1-alpha)+f.trend*alpha
    inputs=np.c_[ext,(f.selected-f.raw).abs(),(f.selected-f.taper).abs(),(f.rich_refit-f.trend).abs()]
    first=f.sort_values('time').groupby('session',sort=False).head(1).index
    subset=np.intersect1d(first,np.flatnonzero(ca));risk=HistGradientBoostingClassifier(max_iter=50,max_leaf_nodes=5,min_samples_leaf=25,l2_regularization=8,random_state=44,early_stopping=False)
    risk.fit(inputs[subset],(f.selected[subset]-f.y[subset]).abs()>=2)
    f['risk']=risk.predict_proba(inputs)[:,1];arms=['frozen',*all_inputs,'asymmetric','selected','taper'];metrics=[];comp=[];triage=[]
    for panel in ('held','seen'):
        z=f[f.panel==panel];ms,cs=evaluate_predictions(z,arms,'rich_refit',clock+'_'+panel);metrics+=ms;comp+=cs
        fs=z.sort_values(['session','time']).drop_duplicates('session').copy();event=(fs.selected-fs.y).abs()>=2
        for score in ['risk','taper','raw','trend']:
            fs['score']=fs.risk if score=='risk' else (fs.selected-fs[score]).abs()
            ordered=fs.sort_values(['score','session'],ascending=[False,True]).index
            for rate in [.01,.05,.10,.20]:
                n=int(np.ceil(len(fs)*rate));hits=int(event.loc[ordered[:n]].sum())
                triage.append(dict(clock=clock,panel=panel,score=score,fraction=rate,sessions=len(fs),events=int(event.sum()),reviewed=n,hits=hits,
                                   precision=hits/n,recall=hits/event.sum() if event.sum() else None))
    joblib.dump(dict(models=models,alpha=alpha,risk=risk),RES/f'uk_fit_{clock}.joblib',compress=3)
    pd.DataFrame(metrics).to_csv(RES/f'uk_metrics_{clock}.csv',index=False);save_json(RES/f'uk_contrasts_{clock}.json',comp)
    pd.DataFrame(triage).to_csv(RES/f'triage_{clock}.csv',index=False)
    f[f.panel!='unused'].to_csv(RES/f'uk_rows_{clock}.csv.gz',index=False)
    save_json(RES/f'uk_registration_{clock}.json',dict(alpha=alpha,selection_calibration_mae={str(a):objective(a) for a in options},counts={k:int(v) for k,v in f.groupby('panel').session.nunique().items()}))
    print(clock,flush=True)

def us():
    field.DATA=DATA;meta=json.loads((RES/'us_ingestion.json').read_text())
    metrics=[];comparisons=[];contrib=[]
    for panel in meta['panels']:
        site=panel.split('_future')[0] if panel.endswith('_future') else panel.split('_overlap_calendar')[0]
        d=field.load_data(panel);base,lag,choices=joblib.load(V3/'results'/f'us_model_{site}_later_same.joblib')
        f=pd.DataFrame({k:d[k] for k in ['session','device','time','raw','y']});legacy=field.apply_legacy(base,d)
        f['residual']=legacy['residual'];f['adaptive_cap']=d['adaptive'];model,thr=choices['lag_trust']
        f['lag_trust']=np.where(model.predict(d['rich'])>thr,d['raw'],field.cap_lag(d,lag))
        ex=d['extra'];f['down']=(ex[:,8:13]<=24).all(1)&(ex[:,3]-ex[:,7]<-.5)
        f['down_rule']=np.where(f.down,f.adaptive_cap,f.lag_trust)
        arms=['lag_trust','adaptive_cap','residual','down_rule'];m,c=evaluate_predictions(f,arms,'adaptive_cap',panel);metrics+=m;comparisons+=c
        for reference in ['lag_trust','residual']:comparisons.extend(evaluate_predictions(f,['down_rule',reference],reference,panel)[1][:1])
        weight=1/(f.session.map(f.session.value_counts())*f.session.nunique())
        for tag,mask in [('down',f.down),('other',~f.down)]:
            for arm in arms:
                e=(f[arm]-f.y).abs()
                contrib.append(dict(panel=panel,tag=tag,method=arm,windows=int(mask.sum()),weight=weight[mask].sum(),contribution=weight[mask]@e[mask]))
        f.to_csv(RES/f'us_rows_{panel}.csv.gz',index=False)
    pd.DataFrame(metrics).to_csv(RES/'us_metrics.csv',index=False);save_json(RES/'us_contrasts.json',comparisons);pd.DataFrame(contrib).to_csv(RES/'us_contribution.csv',index=False)
if __name__=='__main__':
    mode=sys.argv[1]
    if mode=='us':us()
    else:uk(mode)
