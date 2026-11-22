import json
import numpy as np,pandas as pd
from followup_io import DATA,RES
from field_models import SITES,read_site,features,weights,ci
def main():
    out=[];rows=[]
    for s in [*SITES,'crowdcharge']:
        if not (DATA/(s+'.npz')).is_file():continue
        z=read_site(s);raw=np.load(DATA/(s+'.npz'));x=raw['X'];mm=raw['mask']
        if s=='crowdcharge':use=np.ones(len(x),bool)
        else:
            meta=z['meta'].sort_values(['start','session']);l=int(np.ceil(.25*len(meta)))
            use=np.isin(z['sid'],meta.iloc[-l:].session)
        conflict=((x[:,-3:]>x[:,5:8]+.5)&mm[:,-3:]).sum(1)>=2
        no_drop=x[:,8]>=x[:,7]-.5
        adaptive=np.where(conflict&no_drop,z['raw'],z['hold'])
        sel=conflict&no_drop
        data=pd.DataFrame(dict(session=z['sid'][use],week=(z['time'][use]//604800).astype(int),device=z['device'][use],adaptive=adaptive[use],persist=z['hold'][use],raw_persist=z['raw'][use],taper=z['taper'][use],y=z['y'][use],used=sel[use]))
        data.to_csv(RES/('field_extra_'+s+'.csv.gz'),index=False)
        w=weights(data.session);er=adaptive[use]-z['y'][use]
        for ref in ['persist','raw_persist','taper']:
            d=data.copy();d['gain']=abs(d.adaptive-d.y)-abs(d[ref]-d.y)
            g=d.groupby('session').agg({'gain':'mean','week':'min','device':'first'})
            sc=ci(g.gain.to_numpy(),g.index);wc=ci(g.gain.to_numpy(),g.week);dc=ci(g.gain.to_numpy(),g.device)
            out.append(dict(site=s,ref=ref,sessions=len(g),windows=len(data),use=np.average(data.used,weights=w),mae=np.average(abs(er),weights=w),bias=np.average(er,weights=w),large=np.average(abs(er)>=2,weights=w),delta=g.gain.mean(),session_lo=sc[0],session_hi=sc[1],week_lo=wc[0],week_hi=wc[1],device_lo=dc[0],device_hi=dc[1]))
    pd.DataFrame(out).to_csv(RES/'field_extra.csv',index=False)
if __name__=='__main__':main()
