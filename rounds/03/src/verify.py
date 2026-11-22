"""Recompute public tables from saved predictions and replay deployment-time inputs."""
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from pci3_io import BASE, DATA, HOME, RES, V2, save
from field import apply_legacy, cap_lag, load_data, subset, uk_models
from summary import CAL, TEST, loadset, weights as axis_weights


def read(path):
    return json.loads(path.read_text())


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source,"sha256").hexdigest()


def check_field():
    uk=load_data("uk_v3")
    previous=set(np.load(V2/"data/crowdcharge_derived.npz")["meta_sid"])
    assert previous.isdisjoint(uk["meta"].session)
    allsites={s:load_data(s) for s in ("caltech","jpl","office_01")}
    splits=read(RES/"us_splits.json");uksplit=read(RES/"uk_split.json")
    development=set(uksplit["fit"]+uksplit["cal"])
    held=uk["meta"].session.isin(uksplit["held_device_later"])
    assert set(uk["meta"].loc[held,"device"]).isdisjoint(uk["meta"].loc[uk["meta"].session.isin(development),"device"])
    usprior={}
    for site,d in allsites.items():
        rows=read(V2/"data"/(site+"_sessions.json"))
        oldids={s["session"] for s in rows}
        with np.load(BASE/f"input/field_final_{site}.npz") as z:
            oldids.update(z["session"])
        assert oldids.isdisjoint(d["meta"].query("not old").session)
        oldkeys={(s["device"],round(s["start"]/30)) for s in rows}
        freshkeys={(r.device,round(r.start/30)) for r in d["meta"].query("not old").itertuples()}
        usprior[site]=len(oldkeys & freshkeys)
    all_metrics=pd.concat([pd.read_csv(RES/f"{region}_metrics.csv") for region in ("uk","us")])
    max_delta=0.;evaluations=0;columns=0;support={}
    for (site,mode),metrics in all_metrics.groupby(["site","mode"]):
        f=pd.read_csv(RES/f"field_rows_{site}_{mode}.csv.gz")
        panel=site+"_"+mode
        if site=="uk":
            ids=uksplit[mode];assert not development.intersection(ids)
            d=subset(uk,ids);basic,mods,kind,alpha=joblib.load(RES/"uk_models.joblib")
            predictions=apply_legacy(basic,d)
            predictions.update(uk_models(d,mods))
            predictions["two_selected"]=(1-alpha)*d["taper"]+alpha*predictions[kind]
            frozen=joblib.load(V2/"results/uk_predictor_frozen.joblib")
            if isinstance(frozen,dict):frozen=frozen.get("models",frozen)
            old=apply_legacy(frozen,d)
            predictions.update({"frozen_US_"+k:old[k] for k in ("ridge","direct","residual","gate")})
        else:
            s=splits[panel];ids=s["test"];d=subset(allsites[site],ids)
            for source,v in s["sources"].items():
                m=allsites[source]["meta"]
                fit,cal=set(v["fit"]),set(v["cal"])
                assert fit.isdisjoint(cal) and (fit|cal).isdisjoint(ids)
                assert m[m.session.isin(fit|cal)].end.max()<s["deadline"]
                assert m[m.session.isin(fit)].end.max()<m[m.session.isin(cal)].start.min()
                if mode.startswith("held_site"):assert site!=source
            basic,lag,mods=joblib.load(RES/("us_model_"+panel+".joblib"))
            predictions=apply_legacy(basic,d);predictions["adaptive_cap"]=d["adaptive"]
            predictions["lag_only"]=cap_lag(d,lag)
            for label,j in (("trust",0),("lag_trust",lag)):
                model,thr=mods[label]
                predictions[label]=np.where(model.predict(d["rich"])>thr,d["raw"],cap_lag(d,j))
        assert np.array_equal(f.session,d["session"]) and set(f.session)==set(ids)
        np.testing.assert_allclose(f.y,d["y"],rtol=0,atol=1e-10)
        for name,p in predictions.items():
            # Pandas writes float32 columns as their shortest round-trippable
            # decimal. Restore the producer's dtype before comparing bits.
            cached=f[name].to_numpy(dtype=p.dtype).astype(np.float64)
            err=float(np.abs(cached-p).max())
            max_delta=max(max_delta,err)
            np.testing.assert_allclose(cached,p,rtol=1e-12,atol=1e-9)
            re=pd.Series(cached,index=f.index)-f.y
            contributions=metrics[(metrics.method==name)&(metrics.regime!="all")].contrib.sum()
            group=metrics[(metrics.method==name)&(metrics.regime=="all")].iloc[0]
            assert np.isclose(contributions,group.mae)
            for regime,r in metrics[metrics.method==name].set_index("regime").iterrows():
                mask=f.regime==regime if regime!="all" else np.ones(len(f),bool)
                e=re[mask];i=f.session[mask]
                # Reconstruct the threshold indicator using the binary matrix; decimal CSV
                # parsing can place an exact two-amp difference one ULP either side.
                binary=(np.abs(p[mask]-d["y"][mask])>=2).astype(float)
                z=[v.groupby(i).mean().mean() for v in (e.abs(),e,e.clip(lower=0),(-e).clip(lower=0))]
                z.append(pd.Series(binary,index=i.index).groupby(i).mean().mean())
                np.testing.assert_allclose(z,[r.mae,r.bias,r.over_pos,r.under_abs,r.large],atol=1e-9)
                evaluations+=1
            columns+=1
        support[panel]=[f.session.nunique(),f.device.nunique(),len(f)]
    return dict(panels=support,model_columns_replayed=columns,field_slice_rows_recomputed=evaluations,
                max_prediction_replay_A=max_delta,us_fresh_near_duplicate_older_device_and_30s=usprior)


def check_sim():
    from mechanism import physical
    from physics_core import BANKS,check_engine,dataset,losses,observable,sim,solve
    from physics_run import make_witness
    from query import decide
    err=check_engine()
    little=dataset("audit","T1",4);reference=physical(little)["long"][:,:,1:]
    pred=[]
    for i in range(4):
        v=observable(little,i);p=BANKS[0][:1096];cur,st=sim(p,v["cmd"])
        fit,mis=losses(cur,st,p,v,"long");pred.append(solve(p,cur,st,v,fit,14,mis)[:,:3])
    diff=float(np.max(abs(reference-np.array(pred))));assert diff<1e-8
    files=[*sorted(RES.glob("physics_*.npz")),*sorted(RES.glob("readout_hybrid_*.npz"))]
    old=set()
    for file in sorted((V2/"results").glob("*.npz")):
        with np.load(file) as z:
            if "ids" in z.files:old.update(z["ids"].ravel().tolist())
    seen=set()
    for f in files:
        with np.load(f) as z:
            ids=z["ids"].tolist()
            assert len(set(ids))==len(ids) and not seen.intersection(ids) and not old.intersection(ids)
            seen.update(ids)
    pmetrics=pd.read_csv(RES/"physics_metrics.csv");sm=read(RES/"physical_calibration.json")
    for panel,frame in pmetrics.groupby("panel"):
        z=loadset("test",TEST if panel=="six_equal" else [panel]);truth=z["truth"];w=axis_weights(z["axis"])
        for row in frame.itertuples():
            a=z[row.method];s=sm[row.method]
            pad=(0 if row.interval=="raw" else s["pooled"] if row.interval=="pooled" else
                np.where(a[:,0,3]>s["threshold_misfit"],s["bin_high"],s["bin_low"])[:,None])
            lo=a[:,:,1]-pad;hi=a[:,:,2]+pad
            np.testing.assert_allclose([((abs(a[:,:,0]-truth)*w).sum(1)).mean(),
                                      ((hi-lo)*w).sum(1).mean(),((lo<=truth+1e-8)&(hi>=truth-1e-8)).all(1).mean()],
                                     [row.mae,row.width,row.joint],atol=1e-10)
    witness=make_witness()
    with np.load(RES/"physics_test_witness.npz") as z:
        for k in z.files:
            if k.startswith(("phys_","query_")):np.testing.assert_allclose(z[k][0],z[k][1],atol=1e-9)
        assert z["truth"][0,0] * z["truth"][1,0]<0
        point=z["truth"][:,0].tolist()
    v=observable(little,0);cur,st=sim(p,v["cmd"]);fit,mis=losses(cur,st,p,v,"short")
    _,post,_=solve(p,cur,st,v,fit,14,mis,True)
    first=decide(post,p,cur,st,v,np.random.default_rng(100))
    changed={**v,"obs":v["obs"].copy()};changed["obs"][:,:8]+=777
    z,mis2=losses(cur,st,p,changed,"short")
    _,post2,_=solve(p,cur,st,changed,z,14,mis2,True)
    second=decide(post2,p,cur,st,changed,np.random.default_rng(100))
    assert first[:2]==second[:2];np.testing.assert_allclose(first[2],second[2],atol=1e-12)
    rm=pd.read_csv(RES/"readout_metrics.csv")
    for panel,rows in rm.groupby("panel"):
        with np.load(RES/f"readout_hybrid_test_{panel}.npz") as d,np.load(RES/f"readout_predictions_{panel}.npz") as y:
            for row in rows.itertuples():
                e=abs(y[row.method]-d["truth"])
                np.testing.assert_allclose((e*axis_weights(d["axis"])).sum(1).mean(),row.mae,atol=1e-10)
    feature_metrics=pd.read_csv(RES/"readout_feature_metrics.csv")
    for panel,rows in feature_metrics.groupby("panel"):
        with np.load(RES/f"readout_hybrid_test_{panel}.npz") as d,np.load(RES/f"readout_feature_predictions_{panel}.npz") as y:
            for row in rows.itertuples():
                e=abs(y[row.model+"_"+row.inputs]-d["truth"])
                np.testing.assert_allclose((e*axis_weights(d["axis"])).sum(1).mean(),row.mae,atol=1e-10)
    return dict(engine_max_A=err,prior_solver_max_A=diff,distinct_physics_readout_ids=len(seen),
                previous_reference_ids_checked=len(old),opposite_effects_A=point,query_hidden_values_replay=True,
                recalculated_interval_rows=len(pmetrics),recalculated_readout_rows=len(rm),feature_ablation_rows=len(feature_metrics))


def check_labels():
    from labels import ARMS
    with np.load(RES/"label_test.npz") as z:
        test=set(z["ids"].ravel());truth=z["truth"];sub=z["sub"]
    assert len(test)==4096
    pool_sets=[set() for _ in range(6)];meta_ids=set();rows_total=0
    for seed in [17,43,97]:
        with np.load(RES/f"label_meta_{seed}.npz") as z:
            source=set(z["source_ids"].ravel());val=set(z["validation_ids"].ravel())
            assert len(z["gain"])==48 and not (test&val or test&source or val&source)
            meta_ids.update(source|val)
        frame=pd.read_csv(RES/f"label_metrics_{seed}.csv")
        for pool in range(6):
            with np.load(RES/f"label_pool_{pool}_{seed}.npz") as z:
                for a in ARMS:
                    ids=set(z["ids_"+a]);assert len(ids)==819 and test.isdisjoint(ids) and meta_ids.isdisjoint(ids)
                    pool_sets[pool].update(ids)
                for _,r in frame[frame.pool==pool].iterrows():
                    e=abs(z[f"{r.method}_{r['order']}_{r['mode']}"]-truth)
                    p=[e[i].mean() if i<2 else np.mean([e[i,sub[i]==s].mean() for s in range(3)]) for i in range(4)]
                    np.testing.assert_allclose([*p,np.mean(p[1:])],r[["T1","T2","T3","T4","ood"]].astype(float),atol=3e-7)
                    rows_total+=1
    assert rows_total==540 and sum(map(len,pool_sets))==len(set.union(*pool_sets))
    warm=pd.read_csv(RES/"label_warm_cost.csv")
    keys=["seed","pool","order","method"]
    assert len(warm)==360 and not warm.duplicated(keys+["mode"]).any()
    assert np.isclose(warm.fixed_max_prediction_delta_A.max(),0.,atol=1e-7)
    assert (warm.query("method=='random'").steps==200).all()
    for (mode,method),g in warm.groupby(["mode","method"]):
        if method=="random":continue
        a=g.groupby("pool").ood.mean()
        b=warm[(warm["mode"]==mode)&(warm.method=="random")].groupby("pool").ood.mean()
        table=pd.read_csv(RES/"label_warm_cost_contrasts.csv")
        row=table[(table["mode"]==mode)&(table.method==method)].iloc[0]
        np.testing.assert_allclose((a-b).mean(),row.delta,atol=1e-7)
    return dict(recomputed_label_rows=rows_total,locked_sources=len(test),distinct_pools=6,
                downstream_model_fits=180,proxy_model_fits=144,warm_replayed_fits=len(warm[keys].drop_duplicates()),
                warm_max_fixed_prediction_delta_A=float(warm.fixed_max_prediction_delta_A.max()))


def main():
    assert digest(HOME/"protocol.json")==(HOME/"protocol.sha256").read_text().split()[0]
    outputs=dict(protocol_sha256=digest(HOME/"protocol.json"),uk_matrix_sha256=digest(DATA/"uk_v3.npz"))
    assert outputs["uk_matrix_sha256"]=="7f9eebc3c419095d23efd898b21f8346055899ce0f515dcb39f6c24c465c4898"
    outputs.update(field=check_field(),simulator=check_sim(),labels=check_labels())
    save(RES/"verification.json",outputs)
    print("Verified field, physical, query, readout and acquisition results.",flush=True)


if __name__=="__main__":
    main()
