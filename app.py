from __future__ import annotations
import joblib
from pathlib import Path
from datetime import datetime, timedelta
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from model import train_predictor, make_snapshot_predictions, build_machine_timeline, load_predictor_artifact
from data import load_azure_dataset, DATA_DIR

st.set_page_config(page_title="ForgeSight | Machine Intelligence", page_icon="⚙️", layout="wide", initial_sidebar_state="expanded")

# ---------------------------- Theme -----------------------------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');
html, body, [class*="css"] {font-family:'DM Sans',sans-serif;}
.stApp {background: radial-gradient(circle at 8% 0%, #17283a 0, #0b1220 34%, #080e18 100%); color:#edf3fb;}
[data-testid="stSidebar"] {background:#0b1421;border-right:1px solid #203247;}
.block-container {padding-top:1.4rem; padding-bottom:2.5rem; max-width:1500px;}
h1,h2,h3 {font-family:'Space Grotesk',sans-serif; letter-spacing:-.03em;}
.hero {padding:22px 26px;border:1px solid #29445e;border-radius:18px;background:linear-gradient(120deg,rgba(26,52,75,.94),rgba(13,25,41,.96));margin-bottom:18px;}
.hero-kicker {color:#67d6c0;font-size:11px;font-weight:700;letter-spacing:.16em;text-transform:uppercase;}
.hero-title {font-family:'Space Grotesk';font-size:30px;font-weight:700;color:#f4f8fc;margin:5px 0 3px;}
.hero-sub {color:#a9bdcf;font-size:13px;}
.metric-card {background:linear-gradient(145deg,#14263a,#101b2a);border:1px solid #263e55;border-radius:15px;padding:16px 18px;min-height:112px;}
.metric-label {color:#9bb0c4;font-size:12px;font-weight:600;}
.metric-value {color:#f2f7fc;font-family:'Space Grotesk';font-size:30px;font-weight:700;margin-top:4px;}
.metric-note {color:#6ed5bd;font-size:11px;margin-top:2px;}
.section-head {font-family:'Space Grotesk';font-size:19px;font-weight:600;margin:8px 0 12px;color:#eaf2fa;}
.small-muted {color:#91a7bb;font-size:12px;}
.status-pill {display:inline-block;padding:4px 9px;border-radius:20px;font-size:11px;font-weight:700;}
div[data-testid="stDataFrame"] {border:1px solid #263d52;border-radius:12px;overflow:hidden;}
.stButton>button {border-radius:9px;border:1px solid #31516c;background:#17324a;color:#eaf6ff;font-weight:600;}
.stButton>button:hover {border-color:#5ad7bf;color:white;background:#1b4057;}
.stTabs [data-baseweb="tab-list"] {gap:8px;background:#0d1927;padding:7px;border:1px solid #22394e;border-radius:12px;}
.stTabs [data-baseweb="tab"] {height:42px;border-radius:8px;color:#a9bed1;}
.stTabs [aria-selected="true"] {background:#1c3b53;color:#fff;}
hr {border-color:#24394c;}
</style>
""", unsafe_allow_html=True)

ROOT = Path(__file__).parent
AUDIT_FILE = ROOT / "audit_log.csv"


def metric(label, value, note=""):
    st.markdown(f'<div class="metric-card"><div class="metric-label">{label}</div><div class="metric-value">{value}</div><div class="metric-note">{note}</div></div>', unsafe_allow_html=True)


def hero(title, subtitle, source_label):
    st.markdown(f'<div class="hero"><div class="hero-kicker">FORGESIGHT · PREDICTIVE MAINTENANCE</div><div class="hero-title">{title}</div><div class="hero-sub">{subtitle}<br><span style="color:#65d7c1">●</span> {source_label}</div></div>', unsafe_allow_html=True)


def load_audit():
    if AUDIT_FILE.exists():
        try: return pd.read_csv(AUDIT_FILE, parse_dates=["decision_time"])
        except Exception: pass
    return pd.DataFrame()

# ---------------------------- Sidebar ---------------------------------------
st.sidebar.markdown("## ⚙️ ForgeSight")
st.sidebar.caption("Workshop machine intelligence")
st.sidebar.markdown("---")
horizon = st.sidebar.select_slider("Prediction horizon", options=[6, 12, 24, 36, 48], value=24, format_func=lambda x: f"{x} hours")
st.sidebar.caption("Prediction is an estimate, not a guarantee of failure prevention.")

try:
    raw = load_azure_dataset(DATA_DIR)
except Exception as exc:
    st.error(f"Dataset loading failed: {exc}")
    st.stop()
if raw is None or raw["telemetry"].empty:
    st.error(f"Put the five PdM CSV files in {DATA_DIR}, then restart the app.")
    st.stop()
source_label = "Microsoft Azure benchmark · historical records · offline replay"

@st.cache_resource(show_spinner="Loading ForgeSight prediction models...")
def get_model(h, stamp):
    data = load_azure_dataset(DATA_DIR)
    artifact = ROOT/"models"/f"forecaster_h{h}.joblib"
    if artifact.exists():
        return load_predictor_artifact(data, artifact, h)
    out = train_predictor(data, h)
    (ROOT/"models").mkdir(exist_ok=True)
    joblib.dump({k: out[k] for k in ("models","best_model","threshold","metrics","horizon")}, artifact)
    return out

try:
    trained = get_model(horizon, tuple(f.stat().st_mtime for f in sorted(DATA_DIR.glob("*.csv"))))
except Exception as exc:
    st.error(f"The forecasting model could not be initialized: {exc}")
    st.stop()
telemetry_frame = raw["telemetry"]
end = telemetry_frame.datetime.max().to_pydatetime()
start = trained["test_start"].ceil("h").to_pydatetime()
snapshot_time = pd.Timestamp(st.sidebar.slider("Replay time (unseen test period)", start, end, end, step=timedelta(hours=1), format="DD MMM YY HH:mm"))

preds = make_snapshot_predictions(raw, trained, snapshot_time, horizon)
if preds.empty:
    st.error("No machine readings are available at the selected timestamp.")
    st.stop()

# status logic uses recorded failure events and telemetry recency; does not claim a live machine run state from historical data.
now = pd.Timestamp(snapshot_time)
last_seen = pd.to_datetime(preds["last_reading"])
stale = (now-last_seen).dt.total_seconds()/3600 > 3
preds["status"] = np.where(preds.fault_recorded, "Fault recorded", np.where(stale, "No recent reading", np.where(preds.risk_score >= trained["threshold"], "At risk", "Reporting")))

hero("Workshop overview", "Know what is operating, what has failed, and what may need attention next.", source_label)

# Tabs keep the app to three practical workspaces.
t1, t2, t3 = st.tabs(["◈  Overview", "▦  Machines & fault history", "⌁  Predictions & inspection"])

with t1:
    total = preds.machine_id.nunique()
    failed_now = int(preds.fault_recorded.sum())
    at_risk = int((preds.status == "At risk").sum())
    reporting = int((preds.status == "Reporting").sum())
    c = st.columns(4)
    with c[0]: metric("MACHINES IN DATA", total, "Distinct machine IDs")
    with c[1]: metric("REPORTING", reporting, "Telemetry available at selected time")
    with c[2]: metric("MACHINES IN FAULT", failed_now, "Recorded fault state by selected time")
    with c[3]: metric("PREDICTED AT RISK", at_risk, f"Next {horizon} operating hours")

    left, right = st.columns([1.5, 1])
    with left:
        st.markdown('<div class="section-head">Machine status</div>', unsafe_allow_html=True)
        status_counts = preds.status.value_counts().rename_axis("Status").reset_index(name="Machines")
        fig = px.bar(status_counts, x="Status", y="Machines", color="Status", text="Machines", color_discrete_map={"Reporting":"#2bc5a6","At risk":"#f2ae4a","Fault recorded":"#f06b73","No recent reading":"#8495a8"})
        fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", height=290, margin=dict(l=10,r=10,t=10,b=10), showlegend=False)
        st.plotly_chart(fig, use_container_width=True)
    with right:
        st.markdown('<div class="section-head">Highest risk machines</div>', unsafe_allow_html=True)
        top = preds.sort_values("risk_score", ascending=False).head(7)
        st.dataframe(top[["machine_id","risk_score","status","top_factor"]].rename(columns={"machine_id":"Machine","risk_score":"Risk score","status":"Status","top_factor":"Key signal"}).assign(**{"Risk score":lambda d:(d["Risk score"]*100).round(1).astype(str)+"%"}), hide_index=True, use_container_width=True)
    st.markdown('<div class="section-head">Latest machine readings</div>', unsafe_allow_html=True)
    display = preds.sort_values("risk_score", ascending=False).copy()
    display["risk_score"] = (display["risk_score"]*100).round(1).astype(str)+"%"
    display = display.rename(columns={"machine_id":"Machine","status":"Status","risk_score":"Failure risk","last_reading":"Last reading"})
    keep = [x for x in ["Machine","Status","Failure risk","Last reading"] if x in display.columns]
    st.dataframe(display[keep], hide_index=True, use_container_width=True)
    st.caption("‘Reporting’ means a reading exists in the selected dataset window; it is not proof that a physical machine is currently running.")

with t2:
    ids = sorted(telemetry_frame["machine_id"].astype(str).unique(), key=lambda v:(len(v),v))
    selected = st.selectbox("Select machine", ids)
    timeline = build_machine_timeline(raw, selected)
    timeline = timeline[timeline.datetime <= now]
    meta = trained.get("machine_meta", pd.DataFrame())
    rowp = preds[preds.machine_id.astype(str) == str(selected)]
    if not rowp.empty:
        p = rowp.iloc[0]
        a,b,d = st.columns(3)
        with a: metric("CURRENT RISK", f"{p.risk_score:.1%}", f"Next {horizon} operating hours")
        with b: metric("CURRENT STATUS", p.status, "Based on available event + telemetry records")
        with d: metric("LAST READING", pd.Timestamp(p.last_reading).strftime("%d %b %Y %H:%M"), "Dataset timestamp")
        st.caption(f"Prediction reliability: {p.reliability}. Key factors: {p.top_factor}")
    st.markdown('<div class="section-head">Sensor history</div>', unsafe_allow_html=True)
    sensor_cols = [x for x in ["volt","rotate","pressure","vibration","temperature","process_temperature","torque"] if x in timeline.columns]
    if sensor_cols:
        chosen_sensor = st.selectbox("Sensor", sensor_cols)
        chart = px.line(timeline, x="datetime", y=chosen_sensor, title=f"{chosen_sensor.replace('_',' ').title()} over time")
        chart.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", height=300, margin=dict(l=10,r=10,t=45,b=10))
        st.plotly_chart(chart, use_container_width=True)
    st.markdown('<div class="section-head">Recorded fault history</div>', unsafe_allow_html=True)
    failures = trained["failures"][trained["failures"].datetime <= now]
    history = failures[failures.machine_id.astype(str) == str(selected)].copy()
    if history.empty:
        st.info("No failure event is recorded for this machine in the selected dataset.")
    else:
        st.dataframe(history.rename(columns={"datetime":"Fault time","failure":"Failed component"}), hide_index=True, use_container_width=True)
        fault_chart=px.scatter(history,x="datetime",y=[0]*len(history),hover_data=[c for c in ["failure"] if c in history],title="Recorded fault timeline")
        fault_chart.update_layout(template="plotly_dark",paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)",height=180,showlegend=False,yaxis=dict(visible=False))
        st.plotly_chart(fault_chart,use_container_width=True)
    st.markdown('<div class="section-head">Sensor data quality</div>', unsafe_allow_html=True)
    latest_row=timeline.tail(1)
    missing_sensors=[c for c in sensor_cols if latest_row[c].isna().any()]
    if missing_sensors: st.warning("Latest reading is missing: "+", ".join(missing_sensors)+". The model uses median imputation for prediction.")
    else: st.success("All displayed sensor fields have a value in the latest reading.")
    error_events=trained["errors"][trained["errors"].datetime <= now] if not trained["errors"].empty else trained["errors"]
    st.markdown('<div class="section-head">Error log</div>', unsafe_allow_html=True)
    eh=error_events[error_events.machine_id.astype(str)==str(selected)] if not error_events.empty else pd.DataFrame()
    if eh.empty: st.info("No non-critical error records for this machine.")
    else: st.dataframe(eh.rename(columns={"datetime":"Error time","errorID":"Error code"}),hide_index=True,use_container_width=True)
    maint = trained["maintenance"][trained["maintenance"].datetime <= now] if not trained["maintenance"].empty else trained["maintenance"]
    st.markdown('<div class="section-head">Maintenance history</div>', unsafe_allow_html=True)
    mh = maint[maint.machine_id.astype(str) == str(selected)] if not maint.empty else pd.DataFrame()
    if mh.empty: st.info("No maintenance event available for this machine.")
    else: st.dataframe(mh.rename(columns={"datetime":"Maintenance time","comp":"Component"}), hide_index=True, use_container_width=True)

with t3:
    st.markdown('<div class="section-head">Failure forecast</div>', unsafe_allow_html=True)
    st.caption(f"Model estimate for a fault within the next {horizon} operating hours. Not a guaranteed failure prediction.")
    risk_table = preds.sort_values("risk_score", ascending=False).copy()
    risk_table["Risk"] = (risk_table.risk_score*100).round(1).astype(str)+"%"
    st.dataframe(risk_table[["machine_id","Risk","status","top_factor","reliability","last_reading"]].rename(columns={"machine_id":"Machine","status":"Status","top_factor":"Key factors","reliability":"Reliability","last_reading":"Last sensor timestamp"}), hide_index=True, use_container_width=True)
    lead=trained["metrics"].set_index("Model").loc[trained["best_model"],"Median lead (h)"]
    st.caption(f"Selected model: {trained['best_model']} · Validation-selected threshold: {trained['threshold']:.2f} · Median warning lead in test: {lead:.1f} recorded hours. Lead time is a test-set summary, not a guarantee for an individual machine.")
    st.markdown('<div class="section-head">Technician inspection planner</div>', unsafe_allow_html=True)
    col1,col2 = st.columns(2)
    with col1: tech_hours = st.number_input("Available technician hours", min_value=0.0, max_value=200.0, value=8.0, step=1.0)
    with col2: inspect_hours = st.number_input("Hours per inspection", min_value=0.5, max_value=24.0, value=1.5, step=0.5)
    force = st.multiselect("Force inspection", ids)
    defer = st.multiselect("Defer inspection", [x for x in ids if x not in force])
    plan = []
    used = 0.0
    ordered = sorted(risk_table.to_dict("records"), key=lambda r: str(r["machine_id"]) not in force)
    for r in ordered:
        mid = str(r["machine_id"]); score = float(r["risk_score"])
        wanted = score >= trained["threshold"] or mid in force
        if mid in defer: status = "Deferred by operator"
        elif not wanted: status = "Monitor"
        elif used + inspect_hours <= tech_hours: status = "Scheduled"; used += inspect_hours
        else: status = "Capacity exceeded"
        plan.append({"Machine":mid,"Risk":f"{score:.1%}","Priority": "High" if score >= trained["threshold"] else "Normal","Decision":status})
    st.write(f"**Technician capacity used:** {used:g} / {tech_hours:g} hours")
    st.dataframe(pd.DataFrame(plan), hide_index=True, use_container_width=True)
    f = trained["failures"]
    due = set(f[(f.datetime > now) & (f.datetime <= now+pd.Timedelta(hours=horizon))].machine_id)
    done = {x["Machine"] for x in plan if x["Decision"]=="Scheduled"}
    st.info(f"Replay check: {len(due)} machine(s) actually failed in the next {horizon} h. Scheduled for inspection: {len(due&done)}. Missed: {len(due-done)}.")
    who = st.text_input("Technician / operator name")
    reason = st.text_input("Decision note (required for manual overrides)", placeholder="Reason for forcing or deferring an inspection")
    if st.button("Save inspection decisions", type="primary"):
        if not who.strip() or ((force or defer) and not reason.strip()):
            st.error("Enter your name, and a reason for any manual override.")
        else:
            audit = pd.DataFrame([{**x,"decision_time":datetime.now().isoformat(timespec="seconds"),"snapshot_time":str(snapshot_time),"horizon_hours":horizon,"reason":reason,"operator":who} for x in plan if x["Decision"]!="Monitor" or x["Machine"] in force])
            if audit.empty: audit=pd.DataFrame([{"Decision":"No inspections","decision_time":datetime.now().isoformat(timespec="seconds"),"reason":reason,"operator":who}]).reindex(columns=["Machine","Risk","Priority","Decision","decision_time","snapshot_time","horizon_hours","reason","operator"])
            audit.to_csv(AUDIT_FILE, mode="a", header=not AUDIT_FILE.exists(), index=False)
            st.success("Decision saved to audit_log.csv")
    with st.expander("Model verification & performance"):
        st.write("Chronological train / validation / test split. Validation is used for threshold selection; final test period is held out.")
        st.dataframe(trained["metrics"].round(3), hide_index=True, use_container_width=True)
        st.caption(f"Selected model: {trained['best_model']} · Alert threshold: {trained['threshold']:.2f}")
        st.write("False-alarm episodes/day, median warning lead time, precision, recall, F1 and PR-AUC are calculated on a later chronological test period. The risk score is not a calibrated confidence percentage.")
        st.markdown("**Error analysis — examples from the held-out test period**")
        if trained["error_examples"].empty: st.success("No false alerts or missed positive windows in the displayed sample.")
        else: st.dataframe(trained["error_examples"].rename(columns={"machine_id":"Machine","datetime":"Time","target":"Actual label","predicted_risk":"Risk score","error_type":"Error type"}),hide_index=True,use_container_width=True)
    with st.expander("Decision audit log"):
        audit = load_audit()
        if audit.empty: st.info("No operator decisions saved yet.")
        else: st.dataframe(audit.tail(200), hide_index=True, use_container_width=True)

st.markdown("---")
st.caption("ForgeSight · Decision-support prototype · Human inspection decision required · No automatic machine control")
