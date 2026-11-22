"""Evaluate recorded current responses against timed input setpoints in public KIT recordings."""
import shutil
from pci4io import *
from fetch_public import SOURCES,digest
ID='charging_uuid'
def aggregate():
    import duckdb
    parquet=DATA/'raw/ev-charging_lf.parquet'
    meta=DATA/'raw/charging.csv'
    for path in (parquet,meta):
        _,alg,expected=SOURCES[path.name];assert digest(path,alg)==expected
    shutil.copyfile(meta,DATA/'kit_recordings.csv')
    con=duckdb.connect();con.execute("SET threads=1");con.execute("SET memory_limit='550MB'")
    spill=DATA/'kit_sql_scratch';spill.mkdir(exist_ok=True)
    con.execute('SET temp_directory=?',[str(spill)])
    frames=[]
    for sid in pd.read_csv(meta)[ID]:
        sql="""select (epoch_ns(timestamp_ns) // 1000000000) as utc,
                avg(greatest(abs(i_l1_a),abs(i_l2_a),abs(i_l3_a))) as current,
                median(setpoint_a) as setpoint, median(soc_percent) as soc, count(*) as observations
                from read_parquet(?) where charging_uuid=? group by 1 order by 1"""
        rows=con.execute(sql,[str(parquet),sid]).fetchdf();rows[ID]=sid;frames.append(rows)
    x=pd.concat(frames,ignore_index=True)
    assert int(x.observations.sum())==24474687 and x[ID].nunique()==18
    x.to_csv(DATA/'kit_seconds.csv.gz',index=False)
    con.close()
def analyze():
    f=pd.read_csv(DATA/'kit_seconds.csv.gz').merge(pd.read_csv(DATA/'kit_recordings.csv'),on=ID,validate='many_to_one')
    records=[];hist=[];per=[]
    for sid,g in f.groupby(ID,sort=False):
        g=g.sort_values('utc');t=g.utc.to_numpy();s=g.setpoint.to_numpy();c=g.current.to_numpy();soc=g.soc.to_numpy()
        model=g.car_brand.iloc[0]+' '+g.car_model.iloc[0]
        v=np.isfinite(c)&np.isfinite(s)&(c>=0)&(c<=128)&(s>=0)&(s<=128)
        per.append(dict(recording=sid,model=model,seconds=len(g),valid_seconds=int(v.sum()),with_soc=int(np.sum((soc>0)&(soc<=100))),
                        obs=int(g.observations.sum()),min_setpoint=float(np.nanmin(s)),max_setpoint=float(np.nanmax(s))))
        changes=np.flatnonzero(abs(np.diff(s))>=2)+1
        for k in changes:
            if k<10 or t[k]-t[k-10]!=10 or not v[k-10:k+1].all() or np.ptp(s[k-10:k])>.5:continue
            past=float(np.median(c[k-3:k]));j=k+1
            while j<len(t) and t[j]-t[k]<30 and t[j]-t[j-1]<=2 and v[j] and abs(s[j]-s[k])<=.5:j+=1
            y=c[k:j];new=float(s[k]);old=float(s[k-1])
            if not len(y):continue
            if old-new>=2 and abs(past-old)<=2:
                below=y<=new+1
                arrived=np.flatnonzero(below[:-1]&below[1:]&(np.diff(t[k:j])==1))
                rows=dict(recording=sid,model=model,utc=int(t[k]),old=old,new=new,previous_current=past,soc=soc[k],
                          follow_n=len(y),follow_s=int(t[j-1]-t[k]),lag_s=float(t[k+arrived[0]]-t[k]) if len(arrived) else np.nan,
                          current_mean=y.mean(),hold_mae=np.abs(y-past).mean(),cap_mae=np.abs(y-min(past,new)).mean())
                records.append(rows)
            first=np.searchsorted(t,t[k]-300)
            ok=v[first:k]&(s[first:k]>=16)&(soc[first:k]>0)&(soc[first:k]<=70)
            if ok.sum()>=30:
                proxy=float(np.quantile(c[first:k][ok],.95))
                hist.append(dict(recording=sid,model=model,utc=int(t[k]),direction='down' if new<old else 'up',prefix_seconds=int(ok.sum()),soc=soc[k],
                                 old=old,new=new,previous_current=past,prefix_q95=proxy,follow_n=len(y),
                                 current_mean=y.mean(),recent_cap_mae=abs(y-min(new,past)).mean(),history_cap_mae=abs(y-min(new,proxy)).mean()))
    ev=pd.DataFrame(records);historical=pd.DataFrame(hist);r=pd.DataFrame(per)
    assert len(ev) and not ev.duplicated(['recording','utc']).any()
    ev.to_csv(RES/'kit_step_events.csv.gz',index=False);historical.to_csv(RES/'kit_prior_current.csv.gz',index=False);r.to_csv(RES/'kit_recording_counts.csv',index=False)
    rows=[]
    def compare(z,name,a,b):
        if not len(z):return
        for metric in ['recording','model']:
            unit=z.groupby(metric)[[a,b]].mean()
            gap=unit[b]-unit[a]
            rows.append(dict(panel=name,unit=metric,units=len(unit),events=len(z),control=unit[a].mean(),candidate=unit[b].mean(),
                            gap=gap.mean(),ci=cluster_interval(gap),wins=int((gap<0).sum())))
    compare(ev,'qualified_down','hold_mae','cap_mae');compare(ev[ev.follow_n==30],'full30_down','hold_mae','cap_mae')
    if len(historical):
        for tag in ['all','down','up']:
            z=historical if tag=='all' else historical[historical.direction==tag]
            compare(z,'prefix_'+tag,'recent_cap_mae','history_cap_mae')
    save_json(RES/'kit_summary.json',dict(observations=int(r.obs.sum()),seconds=len(f),recordings=len(r),models=r.model.nunique(),qualified_events=len(ev),
        recorded_convergence=int(ev.lag_s.notna().sum()),censored=int(ev.lag_s.isna().sum()),lag_quantiles_among_detected={str(q):ev.lag_s.dropna().quantile(q) for q in [.25,.5,.75,.9,.95]},
        within5_observed=int((ev.lag_s<=5).sum()),prefix_events=len(historical),comparisons=rows))
if __name__=='__main__':
    if '--raw' in sys.argv or not (DATA/'kit_seconds.csv.gz').exists():aggregate()
    analyze()
