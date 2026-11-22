"""Secondary comparison against using the published setpoint alone, plus the affected step ranges."""
from pci4io import *
def main():
    data=pd.read_csv(DATA/'kit_seconds.csv.gz')
    by={s:g.sort_values('utc') for s,g in data.groupby('charging_uuid')}
    ev=pd.read_csv(RES/'kit_step_events.csv.gz')
    hist=pd.read_csv(RES/'kit_prior_current.csv.gz')
    out=[]
    for typ,df in [('down',ev),('prefix',hist)]:
        direct=[]
        for row in df.itertuples():
            q=by[row.recording];u=q.utc.to_numpy();k=u.searchsorted(row.utc);y=q.current.to_numpy()[k:k+row.follow_n]
            assert len(y)==row.follow_n and abs(y.mean()-row.current_mean)<1e-6
            direct.append(abs(y-row.new).mean())
        df['setpoint_mae']=direct
        groups={'all':df,'to_zero':df[df.new==0],'to_positive':df[df.new>0]} if typ=='down' else {tag:df[df.direction==tag] for tag in ['up','down']}
        cols=['hold_mae','cap_mae'] if typ=='down' else ['recent_cap_mae','history_cap_mae']
        for tag,z in groups.items():
            if not len(z):continue
            model=z.groupby('model')[[*cols,'setpoint_mae']].mean()
            delta=model[cols[1]]-model.setpoint_mae
            out.append(dict(experiment=typ,slice=tag,events=len(z),models=len(model),observations=z.follow_n.sum(),
                measures=model.mean().to_dict(),delta_candidate_minus_setpoint=delta.mean(),ci=cluster_interval(delta),wins=int((delta< -1e-8).sum())))
    save_json(RES/'kit_additional_baselines.json',out)
if __name__=='__main__':main()
