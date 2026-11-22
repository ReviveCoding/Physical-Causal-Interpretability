"""Post-evaluation diagnostics. No model or threshold is selected here."""
import argparse
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from pci3_io import DATA, RES, save
from field import cap_lag, load_data, subset
from field_models import weights


def field_diagnostics():
    uk = load_data("uk_v3")
    splits = json.loads((RES / "uk_split.json").read_text())
    _, models, _, _ = joblib.load(RES / "uk_models.joblib")
    training = subset(uk, splits["fit"])
    rate = np.average(training["y"] <= training["raw"] - 2, weights=weights(training["session"]))
    rows = []
    for panel in ("later_seen", "held_device_later", "never_seen_in_v2_held"):
        d = subset(uk, splits[panel])
        w = weights(d["session"])
        flag = d["y"] <= d["raw"] - 2
        prob = models[0].predict_proba(d["rich"])[:, 1]
        rows.append(dict(panel=panel, observed_fraction=np.average(flag, weights=w),
                         called_fraction=np.average(prob > .5, weights=w),
                         recall=np.average((prob > .5)[flag], weights=w[flag]),
                         precision=np.average(flag[prob > .5], weights=w[prob > .5]),
                         brier=np.average((flag-prob)**2, weights=w),
                         training_rate_brier=np.average((flag-rate)**2, weights=w),
                         auroc=roc_auc_score(flag,prob,sample_weight=w),
                         average_precision=average_precision_score(flag,prob,sample_weight=w)))
    pd.DataFrame(rows).to_csv(RES / "uk_drop_diagnostics.csv",index=False)
    rows = []
    splits = json.loads((RES / "us_splits.json").read_text())
    for tag, split in splits.items():
        if "sources" not in split:
            continue
        site = next(s for s in ("caltech","jpl","office_01") if tag.startswith(s+"_"))
        d = subset(load_data(site), split["test"])
        _, lag, models = joblib.load(RES / ("us_model_"+tag+".joblib"))
        model, threshold = models["lag_trust"]
        capped = model.predict(d["rich"]) <= threshold
        clipped_in_practice = capped & (np.abs(cap_lag(d,lag)-d["raw"]) > 1e-8)
        f = pd.read_csv(RES / ("field_rows_"+tag+".csv.gz"))
        assert np.array_equal(f.session, d["session"])
        changed = np.ptp(d["extra"][:,3:8], axis=1) > .5
        stale = d["extra"][:,8] > 24
        for name, mask in (("all", np.ones(len(f),bool)), ("pilot_varied_5min", changed),
                           ("pilot_stale_24s", stale), ("pilot_stable_fresh",~changed & ~stale)):
            if not mask.any():
                continue
            w = weights(d["session"][mask])
            r = dict(panel=tag, group=name, sessions=len(set(d["session"][mask])), windows=int(mask.sum()))
            for method in ("raw","clipped","adaptive_cap","lag_only","trust","lag_trust"):
                r[method] = np.average(abs(f[method].to_numpy()[mask]-d["y"][mask]),weights=w)
            r["changed_vs_raw"] = np.average(clipped_in_practice[mask],weights=w)
            r["cap_chosen"] = np.average(capped[mask],weights=w)
            rows.append(r)
    pd.DataFrame(rows).to_csv(RES/"us_timing_diagnostics.csv",index=False)


def label_exposure():
    from data import setup
    from sensitivity import signatures
    seen = set()
    initial = [("main/initial",3072,True), ("main/discover",2048,False),
               ("main/loss",4096,False), ("main/pool",4096,False)]
    for role, size, init in initial:
        for s in signatures(setup(role,"T1",size,initializer=init)):
            seen.update(s)
    for label, count in (("pool",6),("meta_pool",4)):
        for idx in range(count):
            for s in signatures(setup(f"pci3/labels/{label}/{idx}","T1",4096)):
                seen.update(s)
    panels=("T1","T2","T3","T4")
    for p in ("T1","D2","D3","D4"):
        for s in signatures(setup("pci3/labels/meta_eval",p,256)):
            seen.update(s)
    with np.load(RES/"label_test.npz") as ref:
        ids, truth, sub = ref["ids"], ref["truth"], ref["sub"]
    retained=[];counts={}
    for i,p in enumerate(panels):
        d=setup("pci3/labels/final",p,1024)
        assert np.array_equal(d["ids"],ids[i])
        mask=np.array([not bool(s & seen) for s in signatures(d,True)])
        retained.append(mask);counts[p]=int((~mask).sum())
    save(RES/"label_exact_exposure.json",dict(test_per_panel=1024,excluded=counts,
        distinct_signatures=len(seen),definition="Factual parameter vector, pack capacity and complete nine-command schedule match any candidate or original/proxy source state; mask/noise ignored."))
    rows=[]
    for path in sorted(RES.glob("label_pool_*.npz")):
        _,_,pool,seed=path.stem.split("_")
        with np.load(path) as raw:
            for method in ("random","diversity","random_blocks","batch_gain","batch_gain_diverse"):
                for order in range(2):
                    error=abs(raw[f"{method}_{order}_fixed"] - truth)
                    vals=[]
                    for i in range(4):
                        keep=retained[i]
                        vals.append(error[i,keep].mean() if i<2 else np.mean([error[i,keep & (sub[i]==s)].mean() for s in range(3)]))
                    rows.append(dict(pool=pool,seed=seed,order=order,method=method,ood=np.mean(vals[1:])))
    pd.DataFrame(rows).to_csv(RES/"label_exact_exposure_sensitivity.csv",index=False)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("component",choices=["field","labels"])
    {"field":field_diagnostics,"labels":label_exposure}[parser.parse_args().component]()
