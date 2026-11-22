"""Independently recompute headline metrics, stored model predictions and data separations."""
import joblib
from pci4io import *
from field4 import uk_matrix
import field
from physical_stats import load_samples,sign_eval
from representation4 import matrices
from altlaw import render
from data import setup
from labels import metrics
def close(a,b,atol=1e-8):
    np.testing.assert_allclose(a,b,rtol=1e-7,atol=atol,equal_nan=True)
def read(n):return json.loads((RES/n).read_text())
def uk():
    prior=set()
    for path in (V2/'data/crowdcharge_derived.npz',V3/'data/uk_v3.npz'):
        with np.load(path) as a:prior.update(a['meta_sid'])
    summaries=[];old_model=joblib.load(V3/'results/uk_models.joblib')[1][1]
    for clk in ['arrival','scheduled','scheduled30','delay120']:
        f,base,rich,ext=uk_matrix(clk);out=pd.read_csv(RES/f'uk_rows_{clk}.csv.gz')
        assert not prior.intersection(f.session) and not set(f.device[f.panel=='held'])&set(f.device[f.panel.isin(['fit','cal'])])
        assert not f.duplicated(['session','time']).any()
        j=f.panel!='unused';np.testing.assert_array_equal(f[j].session,out.session)
        close(out.y,f[j].y,4e-6)
        fit=joblib.load(RES/f'uk_fit_{clk}.joblib');mods=fit['models']
        def predict(model,x):return np.maximum(0,f.taper[j]+model.predict(x[j]))
        for arm,m,x in [('frozen',old_model,rich),('binned',mods['binned'],base),('instant_only',mods['instant_only'],np.c_[base,f.instant,f.instant-f.raw]),('rich_refit',mods['rich_refit'],rich),('trend',mods['trend'],ext),('asymmetric',mods['asymmetric'],ext)]:
            close(out[arm],predict(m,x),1e-5)
        close(out.selected,out.rich_refit*(1-fit['alpha'])+out.trend*fit['alpha'],3e-6)
        m=pd.read_csv(RES/f'uk_metrics_{clk}.csv')
        for v in m.itertuples():
            z=out[out.panel==v.panel.split('_')[-1]];e=z[v.method]-z.y
            close(v.mae,e.abs().groupby(z.session).mean().mean(),2e-6);close(v.large_under,(e<=-2).groupby(z.session).mean().mean(),1e-6)
        triage=pd.read_csv(RES/f'triage_{clk}.csv')
        for cell in triage.itertuples():
            first=out[out.panel==cell.panel].sort_values(['session','time']).drop_duplicates('session').copy()
            first['score']=first.risk if cell.score=='risk' else abs(first.selected-first[cell.score])
            order=first.sort_values(['score','session'],ascending=[False,True])
            errors=(order.selected-order.y).abs()>=2
            assert int(errors.sum())==cell.events and int(errors.iloc[:cell.reviewed].sum())==cell.hits
        summaries.append(len(out))
    return summaries
def us():
    field.DATA=DATA;r=read('us_ingestion.json');m=pd.read_csv(RES/'us_metrics.csv')
    counts=json.loads((DATA/'us_counts.json').read_text());assert r['unused_source_counts']==counts and r['examined']==sum(r['screen'].values())
    prior=set()
    for site in ['caltech','jpl','office_01']:
        with np.load(BASE/'input'/f'field_final_{site}.npz') as z:prior.update(z['session'])
        with np.load(V3/'data'/f'{site}.npz') as z:prior.update(z['meta_sid'])
        prior.update(x['session'] for x in json.loads((V2/'data'/f'{site}_sessions.json').read_text()))
    total=0
    for p in r['panels']:
        site=p.rsplit('_future',1)[0] if p.endswith('_future') else p.rsplit('_overlap_calendar',1)[0]
        z=np.load(DATA/(p+'.npz'));assert not set(z['meta_sid'])&prior
        if p.endswith('future'):assert z['meta_start'].min()>r['prior_last'][site]
        else:assert z['meta_start'].max()<=r['prior_last'][site]
        prior.update(z['meta_sid']);d=field.load_data(p);b,lag,opts=joblib.load(V3/'results'/f'us_model_{site}_later_same.joblib')
        f=pd.read_csv(RES/f'us_rows_{p}.csv.gz');total+=len(f);close(d['y'],f.y,5e-5)
        close(field.apply_legacy(b,d)['residual'],f.residual,5e-5)
        close(d['adaptive'],f.adaptive_cap,5e-5);net,thr=opts['lag_trust'];estimate=np.where(net.predict(d['rich'])>thr,d['raw'],field.cap_lag(d,lag))
        close(estimate,f.lag_trust,5e-5)
        ex=d['extra'];down=(ex[:,8:13]<=24).all(1)&(ex[:,3]-ex[:,7]<-.5)
        np.testing.assert_array_equal(f.down,down);close(np.where(down,d['adaptive'],estimate),f.down_rule,5e-5)
        for v in m[m.panel==p].itertuples():close((f[v.method]-f.y).abs().groupby(f.session).mean().mean(),v.mae,2e-6)
    return total
def physics():
    m=pd.read_csv(RES/'physics_metrics4.csv');q=pd.read_csv(RES/'query_metrics4.csv');cal=read('physics_calibration4.json')
    d=load_samples('test');dev=load_samples('development')
    assert len(set(d['ids']))==1152 and len(set(dev['ids']))==576 and not set(d['ids'])&set(dev['ids'])
    for row in m.itertuples():
        mask=np.ones(len(d['ids']),bool) if row.panel=='all' else d['panel']==row.panel
        z=d['phys_'+row.method][mask];y=d['truth'][mask];pad=cal['phys_'+row.method][row.calibration]
        close(row.mae,abs(z[:,:,0]-y).mean());close(row.width,(z[:,:,2]-z[:,:,1]+2*pad).mean())
        close(row.joint,((y>=z[:,:,1]-pad-1e-8)&(y<=z[:,:,2]+pad+1e-8)).all(1).mean())
    for row in q.itertuples():
        mask=np.ones(len(d['ids']),bool) if row.panel=='all' else d['panel']==row.panel
        z=d['obs_'+row.method][mask];y=d['truth'][mask];c,e=sign_eval(z,y,cal['obs_'+row.method])
        assert row.called==int(c.sum()) and row.wrong==int(e.sum());close(row.mae,abs(z[:,:,0]-y).mean())
    order=np.argsort([sha('router_batch|'+v) for v in d['ids']]);t=np.load(RES/'timed_predictions.npz')
    np.testing.assert_array_equal(d['ids'][order],t['ids'])
    for a,b in [('dense','dense'),('uniform','uniform_equal_candidates'),('adaptive','adaptive')]:
        close(d['phys_'+a][order],t[b],1e-8)
    assert np.all(d['routed'][order].reshape(-1,48).sum(1)==24)
    witness=np.load(RES/'physics_test_witness.npz');assert witness['truth'][0,0]*witness['truth'][1,0]<0
    for key in ['obs_none','obs_bms','obs_high','obs_low','obs_history']:close(witness[key][0],witness[key][1],1e-6)
    return [len(m),len(q)]

def ranges():
    from physical4 import build_data,observable,available,sim,losses,solve,BANKS,DISC,per_root
    from physical_stats import radius,joint_q
    selected=pd.read_csv(RES/'range_factorial.csv');parts={};dev={}
    for p in PANELS:
        parts[p]=dict(np.load(RES/f'range_test_{p}.npz'));dev[p]=dict(np.load(RES/f'range_development_{p}.npz'))
        local=dict(np.load(RES/f'physics_test_{p}.npz'));np.testing.assert_array_equal(local['ids'],parts[p]['ids'])
        raw=build_data('test',p,192);i=28
        rec,actions,scores,prio,_,_=per_root(raw,i,'test',p)
        for name,val in rec.items():close(val,local[name][i],1e-7)
        np.testing.assert_array_equal(actions,local['actions'][i]);close(scores,local['scores'][i]);close(prio,local['priority'][i])
        v=observable(raw,i);pvec=BANKS[1];cur,st=sim(pvec,v['cmd'])
        for n in [1024,4096]:
            k=n+len(DISC)
            for loss in ['fixed','robust']:
                cost,mis=losses(cur[:k],st[:k],pvec[:k],v,'long',available(raw,i,'bms'),loss)
                close(solve(pvec[:k],cur[:k],st[:k],v,cost,14,mis),parts[p][f'wide_{n}_{loss}'][i])
    for x in selected.itertuples():
        names=PANELS if x.panel=='all' else (x.panel,)
        radii=[radius(dev[p][x.method],dev[p]['truth']) for p in PANELS]
        pad=joint_q(np.concatenate(radii)) if x.calibration=='pooled' else max(joint_q(rr) for rr in radii)
        y=np.concatenate([parts[p]['truth'] for p in names]);a=np.concatenate([parts[p][x.method] for p in names])
        close(x.mae,abs(a[:,:,0]-y).mean());close(x.width,(a[:,:,2]-a[:,:,1]+2*pad).mean())
        close(x.joint,((a[:,:,1]-pad<=y+1e-8)&(a[:,:,2]+pad>=y-1e-8)).all(1).mean())
    return len(selected)

def representations():
    m=pd.read_csv(RES/'rep_summary.csv');sc,reg,lin=joblib.load(RES/'rep_readouts.joblib')
    dids=set()
    for family in ['nominal','two_term']:dids.update(np.load(RES/f'rep_inputs_development_{family}_ordinary.npz')['ids'])
    for (family,ctrl),rows in m.groupby(['family','control']):
        g=dict(np.load(RES/f'rep_inputs_test_{family}_{ctrl}.npz'))
        assert not dids.intersection(g['ids'])
        out=np.load(RES/f'rep_pred_{family}_{ctrl}.npz');pred,x,p=matrices(g);xx=sc.transform(x.reshape(-1,x.shape[-1]))
        pred['contrastive']=reg.predict(np.c_[xx,np.ones(len(xx))]).reshape(-1,2)
        pred['physical_residual']=pred['physical']+lin.predict(p.reshape(-1,p.shape[-1])).reshape(-1,2)
        for k,a in pred.items():close(out[k],a)
        for z in rows.itertuples():
            y=g['y'];sel=np.ones(len(y),bool) if z.subset=='all' else (y.prod(1)<0)&(abs(y).min(1)>=1)
            truth=y[sel];out0=pred[z.method][sel];assert len(out0)==z.roots
            close(z.mae,abs(out0-truth).mean());close(z.both_sign,(np.sign(out0)==np.sign(truth)).all(1).mean())
            null=abs(truth)<1e-8
            if null.any():close(z.false_null_1A,(abs(out0[null])>=1).mean())
    return len(m)
def labels():
    tests=[render(setup('pci4/labels/final',p,768),True) for p in ['T1','T2','T3','T4']]
    truth=np.load(RES/'label_truth.npz');close(truth['y'],np.stack([t['y'][:,0] for t in tests]))
    hold=set(truth['ids'].ravel());assert len(hold)==3072
    used=set(hold);pools={}
    for p in range(6):
        ids=set(setup('pci4/labels/pool/'+str(p),'T1',4096)['ids']);assert len(ids)==4096 and not used&ids
        pools[p]=ids;used|=ids
    count=0;cost=0
    for seed in (17,43):
        prior=np.load(V3/'results'/f'label_meta_{seed}.npz')
        assert not used.intersection(set(prior['source_ids'].ravel())|set(prior['validation_ids'].ravel())|set(np.load(V3/'results/label_test.npz')['ids'].ravel()))
        for p in range(6):
            z=np.load(RES/f'label_{seed}_{p}.npz');tab=pd.read_csv(RES/f'label_{seed}_{p}.csv')
            for r in tab.itertuples():
                idx=set(z[f'ids_{r.method}_{r.budget}']);assert len(idx)==r.budget and idx<=pools[p]
                close(metrics(z[f'p_{r.method}_{r.budget}'],tests),[r.T1,r.T2,r.T3,r.T4,r.ood],1e-6);count+=1
            out=np.load(RES/f'label_cost_{seed}_{p}.npz')
            for r in pd.read_csv(RES/f'label_cost_{seed}_{p}.csv').itertuples():
                close(metrics(out[r.regime+'_'+r.method],tests)[-1],r.ood,1e-6);assert r.fixed_pred_delta_A<1e-4
                if r.method=='random':assert r.steps==200
                cost+=1
    return [count,cost]
def external():
    rows=pd.read_csv(RES/'uk_allocation_events.csv.gz');a=read('uk_allocation_summary.json')
    assert len(rows)==a['events'] and int(rows.lag.isna().sum())==a['not_matched_before_censor']
    ev=pd.read_csv(RES/'kit_step_events.csv.gz');r=read('kit_summary.json')
    assert len(ev)==r['qualified_events'] and ev.lag_s.isna().sum()==r['censored']
    assert not ev.duplicated(['recording','utc']).any() and int(pd.read_csv(RES/'kit_recording_counts.csv').obs.sum())==24474687
    for item in r['comparisons']:
        if item['panel']!='qualified_down':continue
        g=ev.groupby(item['unit'])[['cap_mae','hold_mae']].mean();close(item['gap'],(g.cap_mae-g.hold_mae).mean())
    timings=pd.read_csv(DATA/'kit_seconds.csv.gz')
    panels={k:(v.utc.to_numpy(),v.current.to_numpy()) for k,v in timings.groupby('charging_uuid')}
    for u in ev.itertuples():
        t,c=panels[u.recording];k=t.searchsorted(u.utc);tt=t[k:k+u.follow_n];yy=c[k:k+u.follow_n]
        assert len(tt)==u.follow_n and tt[0]==u.utc
        crossed=np.flatnonzero((yy[:-1]<=u.new+1)&(yy[1:]<=u.new+1)&(np.diff(tt)==1))
        lag=tt[crossed[0]]-tt[0] if len(crossed) else np.nan
        close(lag,u.lag_s);close(abs(yy-u.previous_current).mean(),u.hold_mae);close(abs(yy-min(u.new,u.previous_current)).mean(),u.cap_mae)
    return [len(rows),len(ev)]
if __name__=='__main__':
    assert hashlib.sha256((ROOT/'protocol.json').read_bytes()).hexdigest()==(ROOT/'protocol.sha256').read_text().split()[0]
    result={k:fn() for k,fn in [('uk_scored_windows',uk),('us_scored_windows',us),('physics_metric_rows',physics),('factorial_rows',ranges),('representation_rows',representations),('label_cells_and_cost_cells',labels),('uk_kit_events',external)]}
    result['passed']=True
    if '--write' in sys.argv:save_json(RES/'verification.json',result)
    print(json.dumps(result))
