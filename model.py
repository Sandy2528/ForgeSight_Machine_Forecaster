from __future__ import annotations
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_score, recall_score, f1_score, average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from data import prepare_dataset

SENSORS = ["volt","rotate","pressure","vibration"]


def load_predictor_artifact(data, artifact_path, horizon):
    """Load a packaged model and add the live-data context needed by the dashboard."""
    artifact = joblib.load(artifact_path)
    failures = _events(data, "failures")
    maintenance = _events(data, "maintenance")
    errors = _events(data, "errors")
    engineered, feature_cols = engineer(data["telemetry"], errors, maintenance)
    telemetry = data["telemetry"]

    # The packaged artifacts contain trained pipelines.  The remaining fields
    # describe the dataset and are derived locally so they remain usable.
    return {
        "data": data,
        "engineered": engineered,
        "models": artifact["models"],
        "metrics": artifact["metrics"],
        "best_model": artifact["best_model"],
        "threshold": float(artifact["threshold"]),
        "failures": failures,
        "maintenance": maintenance,
        "errors": errors,
        "machine_meta": data.get("machines", pd.DataFrame()),
        "features": feature_cols,
        "feature_medians": engineered[feature_cols].median(),
        "error_examples": pd.DataFrame(),
        "horizon": horizon,
        "test_start": telemetry["datetime"].quantile(.8),
        "history_ids": set(failures.machine_id),
    }


def _events(data, key):
    x = data.get(key, pd.DataFrame()).copy()
    if x.empty: return x
    x["machine_id"] = x.machine_id.astype(str)
    x["datetime"] = pd.to_datetime(x.datetime, errors="coerce")
    return x.dropna(subset=["datetime"])


def engineer(telemetry, errors=None, maintenance=None):
    d = telemetry.copy()
    d["machine_id"] = d.machine_id.astype(str)
    d["datetime"] = pd.to_datetime(d.datetime, errors="coerce")
    d = d.dropna(subset=["datetime"]).sort_values(["machine_id","datetime"]).reset_index(drop=True)
    for s in SENSORS:
        if s not in d: d[s] = np.nan
        d[s] = pd.to_numeric(d[s], errors="coerce")
    # Causal rolling features: only current/past telemetry is used.
    feature_cols = []
    # A new segment starts at every repair or fault, so rolling values never cross it.
    cuts = ([maintenance] if maintenance is not None and not maintenance.empty else [])
    d["segment"] = 0
    for mid, ix in d.groupby("machine_id").groups.items():
        for c in cuts:
            t = np.sort(c.loc[c.machine_id.astype(str)==mid, "datetime"].to_numpy())
            d.loc[ix,"segment"] = np.searchsorted(t, d.loc[ix,"datetime"].to_numpy(), side="right")
    for s in SENSORS:
        g = d.groupby(["machine_id","segment"])[s]
        d[f"{s}_current"] = d[s]
        d[f"{s}_mean6"] = g.transform(lambda z: z.rolling(6, min_periods=1).mean())
        d[f"{s}_std6"] = g.transform(lambda z: z.rolling(6, min_periods=2).std())
        d[f"{s}_diff1"] = g.diff()
        feature_cols += [f"{s}_current",f"{s}_mean6",f"{s}_std6",f"{s}_diff1"]
    d["reading_age_hours"] = d.groupby("machine_id").datetime.diff().dt.total_seconds().div(3600).fillna(0)
    feature_cols += ["reading_age_hours"]
    if errors is not None and not errors.empty:
        e = errors[["machine_id","datetime"]].copy().sort_values("datetime")
        # count of errors in trailing 24h, joined without future information
        vals=[]
        for mid, grp in d.groupby("machine_id", sort=False):
            eg=e[e.machine_id.astype(str)==str(mid)].datetime.sort_values().astype("datetime64[ns]").astype("int64").to_numpy()
            tt=grp.datetime.astype("datetime64[ns]").astype("int64").to_numpy()
            left=tt-24*3600*10**9
            counts=np.searchsorted(eg,tt,side="right")-np.searchsorted(eg,left,side="left")
            vals.extend(zip(grp.index,counts))
        errcol=pd.Series(0,index=d.index,dtype=float)
        for i,v in vals: errcol.loc[i]=v
        d["errors_24h"] = errcol
    else: d["errors_24h"] = 0
    feature_cols.append("errors_24h")
    if maintenance is not None and not maintenance.empty:
        maint=maintenance[["machine_id","datetime"]].copy()
        maint["machine_id"]=maint.machine_id.astype(str)
        maint=maint.rename(columns={"datetime":"maintenance_datetime"})
        d=pd.merge_asof(d.sort_values("datetime"), maint.sort_values("maintenance_datetime"), left_on="datetime", right_on="maintenance_datetime", by="machine_id", direction="backward")
        d["hours_since_maintenance"]=(d.datetime-d.maintenance_datetime).dt.total_seconds()/3600
        d["hours_since_maintenance"]=d["hours_since_maintenance"].fillna((d.datetime-d.datetime.min()).dt.total_seconds()/3600)
        d=d.drop(columns=["maintenance_datetime"],errors="ignore")
    else: d["hours_since_maintenance"]=(d.datetime-d.datetime.min()).dt.total_seconds()/3600
    feature_cols.append("hours_since_maintenance")
    return d, feature_cols


def _label_rows(d, failures, horizon, maintenance=None):
    d=d.copy(); d["target"]=np.nan; d["hours_to_fault"]=np.nan
    if failures.empty: return d
    f=failures[["machine_id","datetime"]].drop_duplicates().copy()
    f["machine_id"]=f.machine_id.astype(str)
    for mid, idx in d.groupby("machine_id").groups.items():
        ix=np.array(list(idx)); ts=d.loc[ix,"datetime"].astype("datetime64[ns]").astype("int64").to_numpy()
        ft=f.loc[f.machine_id==str(mid),"datetime"].astype("datetime64[ns]").astype("int64").sort_values().to_numpy()
        pos=np.searchsorted(ft,ts,side="right")
        nxt=np.full(len(ts),np.nan)
        ok=pos<len(ft); nxt[ok]=ft[pos[ok]]
        delta=(nxt-ts)/3.6e12
        d.loc[ix,"hours_to_fault"]=delta
        d.loc[ix,"target"]=((delta>0)&(delta<=horizon)).astype(float)
        # Exclude post-failure rows until the next recorded maintenance reset.
        mt = np.array([], dtype=np.int64)
        if maintenance is not None and not maintenance.empty:
            mt = maintenance.loc[maintenance.machine_id.astype(str)==str(mid), "datetime"].dropna().astype("datetime64[ns]").astype("int64").sort_values().to_numpy()
        for failure_ns in ft:
            next_maint_pos = np.searchsorted(mt, failure_ns, side="left")
            repair_ns = mt[next_maint_pos] if next_maint_pos < len(mt) else np.iinfo(np.int64).max
            invalid = (ts >= failure_ns) & (ts < repair_ns)
            d.loc[ix[invalid], "target"] = np.nan
        d.loc[ix[np.isin(ts,ft)],"target"]=np.nan
    # Censoring: with no fault seen and less than a full horizon of follow-up, the label is unknown.
    end=d.datetime.max()-pd.Timedelta(hours=horizon)
    d.loc[(d.datetime>end)&(d.target==0),"target"]=np.nan
    return d


def _alarm_metrics(test, scores, threshold, horizon):
    y=test.target.astype(int).to_numpy(); alert=scores>=threshold
    precision=precision_score(y,alert,zero_division=0); recall=recall_score(y,alert,zero_division=0); f1=f1_score(y,alert,zero_division=0)
    try: pr=average_precision_score(y,scores)
    except Exception: pr=0.0
    t=test.copy(); t["alert"]=alert
    # Count contiguous false-alert episodes per machine, not every hourly row.
    false=t.alert & (t.target==0)
    starts=false & ~false.groupby(t.machine_id).shift(fill_value=False)
    days=max((t.datetime.max()-t.datetime.min()).total_seconds()/86400,1)
    false_day=float(starts.sum()/days)
    pos=t[t.target==1].copy()
    pos["event"]=pos.datetime+pd.to_timedelta(pos.hours_to_fault,unit="h")
    keys=["machine_id","event"]
    n=len(pos[keys].drop_duplicates()); hit=pos[pos.alert].groupby(keys).hours_to_fault.max()
    return {"Precision":precision,"Recall":recall,"F1":f1,"PR-AUC":pr,"False alarms/day":false_day,"Event recall":len(hit)/n if n else 0.0,"Median lead (h)":float(hit.median()) if len(hit) else 0.0}


def train_predictor(data, horizon=24):
    if not isinstance(data,dict):
        data=prepare_dataset(data)
    telemetry=data["telemetry"].copy(); failures=_events(data,"failures"); maintenance=_events(data,"maintenance"); errors=_events(data,"errors")
    d,cols=engineer(telemetry,errors,maintenance)
    d=_label_rows(d,failures,horizon,maintenance)
    known=d.dropna(subset=["target"]).copy()
    if known.empty or known.target.nunique()<2:
        raise ValueError("There are not enough labelled fault and non-fault examples to train. Check the failure event file and selected horizon.")
    t1,t2=known.datetime.quantile([.6,.8])
    gap=pd.Timedelta(hours=horizon)
    train=known[known.datetime<=t1-gap]; val=known[(known.datetime>t1)&(known.datetime<=t2-gap)]; test=known[known.datetime>t2]
    if train.target.nunique()<2 or val.empty or test.empty:
        raise ValueError("Not enough chronological training/validation/test data. Use the full public benchmark files.")
    specs={"Usage-age baseline": ( ["hours_since_maintenance"], LogisticRegression(max_iter=1500,class_weight="balanced") ),
           "Logistic regression": (cols, LogisticRegression(max_iter=1500,class_weight="balanced")),
           "Random forest": (cols, RandomForestClassifier(n_estimators=60,max_depth=14,max_samples=0.3,min_samples_leaf=5,class_weight="balanced_subsample",random_state=42,n_jobs=-1))}
    models={}; results=[]
    for name,(model_cols,clf) in specs.items():
        pipe=make_pipeline(SimpleImputer(strategy="median"),StandardScaler(),clf)
        pipe.fit(train[model_cols],train.target.astype(int))
        pv=pipe.predict_proba(val[model_cols])[:,1]
        thresholds=np.arange(.05,.91,.025)
        threshold=max(thresholds,key=lambda th:f1_score(val.target.astype(int),pv>=th,zero_division=0))
        ps=pipe.predict_proba(test[model_cols])[:,1]
        metrics=_alarm_metrics(test,ps,threshold,horizon)
        metrics["Model"]=name; metrics["Validation F1"]=f1_score(val.target.astype(int),pv>=threshold,zero_division=0)
        results.append(metrics); models[name]=(pipe,model_cols,float(threshold))
    metrics=pd.DataFrame(results)
    best=metrics.sort_values(["Validation F1"],ascending=False).iloc[0]["Model"]
    machines=data.get("machines",pd.DataFrame())
    best_pipe,best_cols,best_threshold=models[best]
    test_eval=test.copy()
    test_eval["predicted_risk"]=best_pipe.predict_proba(test_eval[best_cols])[:,1]
    test_eval["prediction"]=test_eval.predicted_risk>=best_threshold
    test_eval["error_type"]=np.select([test_eval.prediction & (test_eval.target==0), (~test_eval.prediction) & (test_eval.target==1)], ["False alert","Missed positive window"], default="Correct")
    error_examples=test_eval[test_eval.error_type!="Correct"][["machine_id","datetime","target","predicted_risk","error_type"]].sort_values("datetime").head(100)
    return {"data":data,"engineered":d,"models":models,"metrics":metrics,"best_model":best,"threshold":models[best][2],"failures":failures,"maintenance":maintenance,"errors":errors,"machine_meta":machines,"features":cols,"feature_medians":train[cols].median(),"error_examples":error_examples,"horizon":horizon,"test_start":t2,"history_ids":set(failures.machine_id)}


def score_snapshot(snapshot, trained):
    model=trained["models"][trained["best_model"]]
    return float(model[0].predict_proba(snapshot[model[1]])[0,1])


def make_snapshot_predictions(data, trained, snapshot_time, horizon):
    telemetry=data["telemetry"].copy() if isinstance(data,dict) else data.copy()
    telemetry["datetime"]=pd.to_datetime(telemetry.datetime)
    now=pd.Timestamp(snapshot_time)
    past=telemetry[telemetry.datetime<=now]
    seen=past[past.datetime>=past.machine_id.map(past.groupby("machine_id").datetime.max())-pd.Timedelta(hours=48)].copy()
    if seen.empty: return pd.DataFrame()
    engineered,cols=engineer(seen,trained["errors"],trained["maintenance"])
    engineered=engineered.sort_values(["machine_id","datetime"])
    failures=trained["failures"]
    model=trained["models"][trained["best_model"]]
    rows=engineered.groupby("machine_id").tail(1)
    base=model[0].predict_proba(rows[model[1]])[:,1]
    drops={}
    if trained["best_model"]!="Usage-age baseline":
        for f in model[1]:
            alt=rows.copy(); alt[f]=trained["feature_medians"].get(f,0)
            drops[f]=base-model[0].predict_proba(alt[model[1]])[:,1]
    out=[]
    for i,(_,r) in enumerate(rows.iterrows()):
        mid=r.machine_id; score=float(base[i])
        top=sorted([(v[i],f) for f,v in drops.items() if v[i]>0.005],reverse=True)[:2]
        missing=[s for s in SENSORS if pd.isna(r[s])]
        limits=[]
        if mid not in set(failures[failures.datetime<=now].machine_id): limits.append("no failure history")
        if missing: limits.append("missing "+", ".join(missing))
        fault=failures[(failures.machine_id.astype(str)==str(mid))&(failures.datetime<=pd.Timestamp(snapshot_time))]
        active_fault=False
        if not fault.empty:
            last_fault=fault.datetime.max()
            repairs=trained["maintenance"][(trained["maintenance"].machine_id.astype(str)==str(mid))&(trained["maintenance"].datetime>=last_fault)&(trained["maintenance"].datetime<=pd.Timestamp(snapshot_time))]
            active_fault=repairs.empty
        out.append({"machine_id":str(mid),"risk_score":score,"last_reading":r.datetime,"reliability":"Limited: "+"; ".join(limits) if limits else "Normal","fault_recorded":active_fault,"top_factor":", ".join(f.replace("_"," ") for _,f in top) if top else "No standout signal"})
    return pd.DataFrame(out)


def build_machine_timeline(data, machine_id):
    telemetry=data["telemetry"] if isinstance(data,dict) else data
    x=telemetry[telemetry.machine_id.astype(str)==str(machine_id)].copy()
    x["datetime"]=pd.to_datetime(x.datetime)
    return x.sort_values("datetime")
