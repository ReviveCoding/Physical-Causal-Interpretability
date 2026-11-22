"""Paired comparisons on identical cutoffs, intervention roots and acquisition pools."""
from pci4io import *
CLOCKS=('arrival','scheduled','scheduled30','delay120')
METHODS=('random','random_blocks','diversity','batch_gain','batch_gain_diverse')
def stat(s):
    return dict(n=len(s),mean=float(s.mean()),ci=cluster_interval(s),wins=int((s<0).sum()))
def main():
    fields=[];panels={}
    for clock in CLOCKS:
        f=pd.read_csv(RES/f'uk_rows_{clock}.csv.gz')
        for panel in ('held','seen'):
            g=f[f.panel==panel].copy()
            for ref in ['rich_refit','frozen']:
                score=(g[ref]-g.y).abs()
                for arm in ['selected','trend','asymmetric','instant_only','binned']:
                    d=((g[arm]-g.y).abs()-score).groupby(g.session).mean()
                    fields.append(dict(clock=clock,panel=panel,ref=ref,method=arm,**stat(d),device_ci=cluster_interval(d,g.groupby('session').device.first().reindex(d.index))))
            if clock in ('scheduled30','delay120'):panels[clock,panel]=g
    matched=[]
    for panel in ('held','seen'):
        x=panels['scheduled30',panel].merge(panels['delay120',panel],on=['session','time'],suffixes=('_fresh','_lag'),validate='one_to_one')
        np.testing.assert_allclose(x.y_fresh,x.y_lag,atol=1e-5)
        for arm in ['frozen','rich_refit','selected']:
            a=(x[arm+'_fresh']-x.y_fresh).abs().groupby(x.session).mean()
            b=(x[arm+'_lag']-x.y_lag).abs().groupby(x.session).mean()
            matched.append(dict(panel=panel,method=arm,windows=len(x),sessions=len(a),normal=a.mean(),delayed=b.mean(),**stat(b-a)))
    save_json(RES/'uk_paired_four_clocks.json',dict(within_clock=fields,matched_delayed=matched))
    files=[RES/f'label_{s}_{p}.csv' for s in (17,43) for p in range(6)]
    d=pd.concat(map(pd.read_csv,files));cost=pd.concat([pd.read_csv(RES/f'label_cost_{s}_{p}.csv') for s in (17,43) for p in range(6)])
    checks=[];old_costs={};unique_counts=0
    for s in (17,43):
        old=json.loads((V3/'results'/f'label_design_check_{s}.json').read_text());old_costs[str(s)]=old['meta_cpu_seconds']
        for p in range(6):
            z=np.load(RES/f'label_{s}_{p}.npz')
            unique_counts+=len({tuple(z[f'ids_{a}_{n}']) for a in METHODS for n in (117,351,819)})
    for limit,table in [(str(n),d[d.budget==n]) for n in (117,351,819)]+[(c,cost[cost.regime==c]) for c in ('online','cold')]:
        sub=table.groupby(['pool','method']).ood.mean().unstack()
        for arm in METHODS:
            for ref in dict.fromkeys(['random','random_blocks','diversity','batch_gain']):
                if arm==ref:continue
                checks.append(dict(regime=limit,method=arm,ref=ref,**stat(sub[arm]-sub[ref])))
    metrics=d.groupby(['budget','method'])[['T1','T2','T3','T4','ood']].mean().reset_index()
    metrics.to_csv(RES/'label_learning_curve.csv',index=False)
    save_json(RES/'label_comparisons.json',dict(configured=len(d),unique_fits=unique_counts,contrasts=checks,prior_cpu_s_per_scorer=old_costs,
             online_cpu=cost[cost.regime=='online'].groupby('method')[['prep_s','training_s','scoring_s','random_budget_s','steps','ood']].mean().to_dict('index'),
             cold=cost[cost.regime=='cold'].groupby('method')[['steps','ood']].mean().to_dict('index'),
             targets=metrics[metrics.method=='random'][['budget','ood']].to_dict('records')))
if __name__=='__main__':main()
