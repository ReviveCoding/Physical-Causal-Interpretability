import sys,json,hashlib
import joblib,numpy as np,pandas as pd
from followup_io import RES,DATA,HOME,save
from field_models import read_site,SITES,fit_sources,preds,evaluate
def freeze():
    z={s:read_site(s) for s in SITES};model,split=fit_sources(z,SITES,float('inf'))
    target=RES/'uk_predictor_frozen.joblib';joblib.dump(model,target,compress=3)
    save('uk_predictor_freeze.json',{'model_sha256':hashlib.file_digest(target.open('rb'),'sha256').hexdigest(),'training':split,'historical_transport':'US trained; no UK training or data-dependent threshold','addendum_sha256':hashlib.sha256((HOME/'field_addendum.txt').read_bytes()).hexdigest()})
def extscore():
    target=RES/'uk_predictor_frozen.joblib';p=json.loads((RES/'uk_predictor_freeze.json').read_text())
    assert hashlib.file_digest(target.open('rb'),'sha256').hexdigest()==p['model_sha256']
    f=DATA/'crowdcharge_derived.npz';a=np.load(f)
    np.savez_compressed(DATA/'crowdcharge.npz',**{k:a[k] for k in ['X','Y','mask','time','sid']})
    meta=[dict(session=str(s),device=str(dev),start=float(t),last=0,n=0) for s,dev,t in zip(a['meta_sid'],a['meta_dev'],a['meta_start'])]
    zz=pd.DataFrame({'id':a['sid'],'time':a['time']}).groupby('id').time.agg(['max','size'])
    for i,row in enumerate(meta):row['last']=float(zz.loc[i,'max']+300);row['n']=int(zz.loc[i,'size'])
    assert len(set(row['session'] for row in meta))==len(meta)
    (DATA/'crowdcharge_sessions.json').write_text(json.dumps(meta))
    from datetime import datetime,timezone
    dates=[datetime.fromtimestamp(row['start'],timezone.utc).date().isoformat() for row in meta]
    save('uk_ingestion.json',{'raw_rows':int(a['num_source_rows']),'sampled_rows':int(a['num_selected_rows']),'sampled_transactions':int(a['num_selected_groups']),'sessions':len(meta),'windows':len(a['Y']),'chargers':len(set(a['meta_dev'])),'dates':[min(dates),max(dates)],'raw_bytes':188915502,'raw_sha256':str(a['original_sha256']),'derived_sha256':hashlib.file_digest(f.open('rb'),'sha256').hexdigest()})
    d=read_site('crowdcharge');ix=np.ones(len(d['y']),bool);pred,use=preds(joblib.load(target),d,ix)
    metrics=[];paired=[];evaluate('crowdcharge','external',d,ix,pred,use,metrics,paired)
    pd.DataFrame(metrics).to_csv(RES/'field_external_metrics.csv',index=False);pd.DataFrame(paired).to_csv(RES/'field_external_paired.csv',index=False)
    print(pd.DataFrame(metrics).query('regime=="all"')[['method','mae','bias','large']].round(4).to_string(index=False),flush=True)
if __name__=='__main__':{'freeze':freeze,'score':extscore}[sys.argv[1]]()
