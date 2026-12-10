"""Smart Energy Scheduler: interactive dashboard for the whole project.

Run from the repository root:
    pip install -r requirements.txt
    streamlit run app.py

Pages
    Overview             headline results, the three-stage pipeline, the tariff
    Scheduler Lab        pick a day and an arrival hour, watch the three policies decide
    Forecast and Classes LSTM forecast and Random Forest classes: metrics, confusion matrix
    Policy Comparison    DQN against both baselines on every day and arrival hour
    Training             DQN learning curve, epsilon schedule, validation checkpoints
    About                method, MDP definition, limitations, reproduction

Everything is computed live from the files in data/ and results/ and from the trained
model results/dqn_model.pt; nothing is hard-coded.
"""
from __future__ import annotations

import inspect
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import torch
from plotly.subplots import make_subplots
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import config as C  # noqa: E402
from src.dqn_agent import DQNAgent, LOG_PATH, MODEL_PATH  # noqa: E402
from src.env import DayData, HouseholdEnv, load_env_frame, tariff_level  # noqa: E402
from src.evaluate import fixed_rule, no_scheduling  # noqa: E402

st.set_page_config(page_title="Smart Energy Scheduler", page_icon="⚡", layout="wide",
                   initial_sidebar_state="expanded")

# ----------------------------------------------------------------------------- constants
REPO_URL = "https://github.com/Ayeshaismail5/smart-energy-ml"
LSTM_FILE = "data/processed/lstm_forecasts.csv"
RF_FILE = "data/processed/rf_predictions.csv"
LSTM_METRICS = "results/lstm_metrics.json"
REQUIRED = [C.HOURLY_FILE, LSTM_FILE, RF_FILE, MODEL_PATH, LOG_PATH]

POLICIES = ["No scheduling", "Fixed rule", "DQN agent"]
POLICY_COLORS = {"No scheduling": "#94a3b8", "Fixed rule": "#f59e0b", "DQN agent": "#22d3a5"}
CLASS_NAMES = ["Low", "Medium", "High"]
CLASS_COLORS = ["#38bdf8", "#fbbf24", "#f87171"]
LEVEL_NAMES = {"offpeak": "Off-peak", "normal": "Normal", "peak": "Peak"}
LEVEL_COLORS = {"offpeak": "#3b82f6", "normal": "#64748b", "peak": "#ef4444"}
LEVEL_FILL = {"offpeak": "rgba(59,130,246,0.16)", "normal": "rgba(0,0,0,0)", "peak": "rgba(239,68,68,0.18)"}
ACCENT = "#22d3a5"

PAGES = ["🏠  Overview", "🧪  Scheduler Lab", "📈  Forecast & Classes",
         "⚖️  Policy Comparison", "🎓  Training", "📘  About"]

CSS = """
<style>
.block-container {padding-top: 1.6rem; padding-bottom: 3rem; max-width: 1400px;}
header[data-testid="stHeader"] {background: transparent;}
footer {visibility: hidden;}
.hero {padding: 1.6rem 1.8rem; border-radius: 20px; margin-bottom: 1.2rem;
  background: radial-gradient(1200px 400px at 0% 0%, rgba(34,211,165,.22), transparent 60%),
              radial-gradient(900px 400px at 100% 0%, rgba(99,102,241,.22), transparent 60%),
              linear-gradient(135deg, #0f1a2e, #0b1220);
  border: 1px solid rgba(148,163,184,.18);}
.hero h1 {margin: 0 0 .35rem 0; font-size: 2.1rem; letter-spacing: -.02em;}
.hero p {margin: 0; color: #b6c2d6; font-size: 1.02rem; max-width: 62rem; line-height: 1.55;}
.pill {display: inline-block; padding: .18rem .65rem; margin: .7rem .4rem 0 0; border-radius: 999px;
  font-size: .78rem; color: #cfe9e2; background: rgba(34,211,165,.12); border: 1px solid rgba(34,211,165,.35);}
.kpi {padding: 1rem 1.15rem; border-radius: 16px; background: #121b2e; height: 100%;
  border: 1px solid rgba(148,163,184,.16); border-top: 3px solid var(--accent);}
.kpi-label {font-size: .78rem; text-transform: uppercase; letter-spacing: .08em; color: #8fa0ba;}
.kpi-value {font-size: 1.9rem; font-weight: 700; line-height: 1.25; margin-top: .15rem;}
.kpi-sub {font-size: .82rem; color: #9fb0c8; margin-top: .1rem;}
.stage {padding: 1.1rem 1.25rem; border-radius: 16px; background: #121b2e; height: 100%;
  border: 1px solid rgba(148,163,184,.16);}
.stage h4 {margin: 0 0 .15rem 0;}
.stage .tag {font-size: .75rem; color: var(--accent); text-transform: uppercase; letter-spacing: .1em;}
.stage .big {font-size: 1.5rem; font-weight: 700; margin: .4rem 0 .1rem 0;}
.stage .small {color: #9fb0c8; font-size: .86rem; line-height: 1.5;}
.policy-card {padding: 1rem 1.15rem; border-radius: 16px; background: #121b2e; height: 100%;
  border: 1px solid rgba(148,163,184,.16); border-left: 5px solid var(--accent);}
.policy-card .name {font-weight: 700; font-size: 1.02rem;}
.policy-card .when {font-size: 1.35rem; font-weight: 700; margin: .25rem 0;}
.policy-card .meta {color: #9fb0c8; font-size: .84rem; line-height: 1.6;}
.chip {display:inline-block; padding:.05rem .5rem; border-radius:999px; font-size:.74rem; font-weight:600;}
section[data-testid="stSidebar"] {border-right: 1px solid rgba(148,163,184,.14);}
div[data-testid="stMetric"] {background:#121b2e; border:1px solid rgba(148,163,184,.16);
  padding:.8rem 1rem; border-radius:14px;}
</style>
"""


# --------------------------------------------------------------------------- helpers
def show(fig: go.Figure, key: str) -> None:
    """Render a Plotly figure full-width (works across Streamlit versions)."""
    try:
        st.plotly_chart(fig, width="stretch", key=key)
    except TypeError:
        st.plotly_chart(fig, use_container_width=True, key=key)


def show_df(df: pd.DataFrame, **kwargs) -> None:
    try:
        st.dataframe(df, width="stretch", **kwargs)
    except TypeError:
        st.dataframe(df, use_container_width=True, **kwargs)


def style(fig: go.Figure, height: int = 420, legend: bool = True) -> go.Figure:
    fig.update_layout(
        template="plotly_dark", height=height, paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)", margin=dict(l=10, r=10, t=40, b=10),
        font=dict(color="#d7e0ee"), hovermode="x unified", showlegend=legend,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
    )
    fig.update_xaxes(gridcolor="rgba(148,163,184,.12)", zeroline=False)
    fig.update_yaxes(gridcolor="rgba(148,163,184,.12)", zeroline=False)
    return fig


def kpi(label: str, value: str, sub: str = "", accent: str = ACCENT) -> str:
    return (f'<div class="kpi" style="--accent:{accent}"><div class="kpi-label">{label}</div>'
            f'<div class="kpi-value">{value}</div><div class="kpi-sub">{sub}</div></div>')


def chip(text: str, color: str) -> str:
    return f'<span class="chip" style="background:{color}33;color:{color};border:1px solid {color}77">{text}</span>'


def pct_drop(base: float, new: float) -> float:
    return (base - new) / base * 100 if base else 0.0


# ------------------------------------------------------------------------------ data
def window_dates(frame: pd.DataFrame) -> list[pd.Timestamp]:
    """Calendar dates of the 48-hour windows in DayData, in the same order as DayData builds them."""
    f = frame.copy()
    f["date"] = f[C.TIMESTAMP_COL].dt.normalize()
    ok = {}
    for date, g in f.groupby("date"):
        if len(g) != 24 or g[C.TIMESTAMP_COL].dt.hour.tolist() != list(range(24)) or g["split"].nunique() != 1:
            continue
        ok[date] = g["split"].iloc[0]
    out = []
    for date in sorted(ok):
        nxt = date + pd.Timedelta(days=1)
        if nxt in ok and ok[nxt] == ok[date]:
            out.append(date)
    return out


@st.cache_resource(show_spinner="Loading data and model...")
def get_bundle() -> SimpleNamespace:
    frame = load_env_frame()
    daydata = DayData(frame)
    dates = window_dates(frame)
    if len(dates) != len(daydata.split):          # safety net: never crash on a label mismatch
        dates = [pd.Timestamp("2000-01-01") + pd.Timedelta(days=i) for i in range(len(daydata.split))]

    base = pd.read_csv(C.HOURLY_FILE, usecols=[C.TIMESTAMP_COL, C.TARGET_COL, "split"])
    base[C.TIMESTAMP_COL] = pd.to_datetime(base[C.TIMESTAMP_COL], format=C.TIME_FORMAT)
    lstm = pd.read_csv(LSTM_FILE, usecols=[C.TIMESTAMP_COL, "predicted_kw"])
    lstm[C.TIMESTAMP_COL] = pd.to_datetime(lstm[C.TIMESTAMP_COL], format=C.TIME_FORMAT)
    rf = pd.read_csv(RF_FILE, usecols=[C.TIMESTAMP_COL, "actual_class", "predicted_class"])
    rf[C.TIMESTAMP_COL] = pd.to_datetime(rf[C.TIMESTAMP_COL], format=C.TIME_FORMAT)
    hourly = base.merge(lstm, on=C.TIMESTAMP_COL, how="left").merge(rf, on=C.TIMESTAMP_COL, how="left")
    hourly = hourly.sort_values(C.TIMESTAMP_COL).reset_index(drop=True)
    return SimpleNamespace(frame=frame, daydata=daydata, dates=dates, hourly=hourly)


@st.cache_resource(show_spinner="Loading DQN...")
def get_agent() -> DQNAgent:
    agent = DQNAgent.load(MODEL_PATH)
    agent.q.eval()
    return agent


def policy_map(agent: DQNAgent) -> dict:
    return {"No scheduling": no_scheduling, "Fixed rule": fixed_rule, "DQN agent": agent.policy}


def make_env(split: str, task_kw: float = 2.0) -> HouseholdEnv:
    return HouseholdEnv(data=get_bundle().daydata, split=split, task_kw=task_kw)


def split_dates(split: str) -> list[pd.Timestamp]:
    env = make_env(split)
    return [get_bundle().dates[i] for i in env.days]


def q_values(agent: DQNAgent, obs: np.ndarray) -> np.ndarray:
    with torch.no_grad():
        return agent.q(torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0))[0].numpy()


def run_episode(env: HouseholdEnv, policy, day: int, arrival: int, agent: DQNAgent | None = None):
    obs, _ = env.reset(options={"day": day, "arrival_hour": arrival})
    steps, info, done = [], {}, False
    while not done:
        q = q_values(agent, obs) if agent is not None else None
        action = int(policy(obs))
        nxt, reward, term, trunc, info = env.step(action)
        steps.append(dict(abs_hour=arrival + len(steps), obs=obs, action=action, q=q, reward=reward))
        obs, done = nxt, term or trunc
    return steps, info


@st.cache_data(show_spinner="Evaluating every policy on every day and arrival hour...")
def evaluate_all(split: str) -> pd.DataFrame:
    agent = get_agent()
    env = make_env(split)
    rows = []
    for name, pol in policy_map(agent).items():
        for d in range(env.n_days):
            for a in env.arrival_hours:
                obs, _ = env.reset(options={"day": d, "arrival_hour": a})
                done = False
                while not done:
                    obs, _, term, trunc, info = env.step(pol(obs))
                    done = term or trunc
                rows.append((name, d, a, info["cost"], info["run_hour"], info["delay_hours"],
                             info["episode_return"], info["forced"], info["peak_load"], info["par"],
                             info["tariff_level"]))
    return pd.DataFrame(rows, columns=["policy", "day", "arrival", "cost", "run_hour", "delay", "ret",
                                       "forced", "peak_load", "par", "level"])


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby("policy")
    out = pd.DataFrame({
        "Mean cost": g["cost"].mean(),
        "Peak load (kW)": g["peak_load"].mean(),
        "Peak-to-average ratio": g["par"].mean(),
        "Average delay (h)": g["delay"].mean(),
        "Peak-hour runs (%)": g["level"].apply(lambda s: (s == "peak").mean() * 100),
        "Mean reward": g["ret"].mean(),
    })
    return out.loc[POLICIES]


def forecast_metrics(y: np.ndarray, p: np.ndarray) -> dict:
    err = p - y
    m = y > 0.1
    return {"MAE": float(np.mean(np.abs(err))), "RMSE": float(np.sqrt(np.mean(err ** 2))),
            "MAPE": float(np.mean(np.abs(err[m] / y[m])) * 100)}


def class_report(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[pd.DataFrame, dict, np.ndarray]:
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=[0, 1, 2], zero_division=0)
    table = pd.DataFrame({"Precision": p, "Recall": r, "F1": f, "Hours": s}, index=CLASS_NAMES)
    macro = {"Accuracy": float((y_true == y_pred).mean()), "Precision": float(p.mean()),
             "Recall": float(r.mean()), "F1": float(f.mean())}
    return table, macro, confusion_matrix(y_true, y_pred, labels=[0, 1, 2])


def fmt_time(date: pd.Timestamp, abs_hour: int) -> str:
    return (date + pd.Timedelta(hours=int(abs_hour))).strftime("%a %d %b, %H:%M")


# ------------------------------------------------------------------------------- pages
def page_header(title: str, subtitle: str) -> None:
    st.markdown(f'<div class="hero"><h1>{title}</h1><p>{subtitle}</p></div>', unsafe_allow_html=True)


def tariff_figure() -> go.Figure:
    hours = list(range(24))
    levels = [tariff_level(h) for h in hours]
    fig = go.Figure(go.Bar(
        x=[f"{h:02d}:00" for h in hours], y=[C.TARIFF[l] for l in levels],
        marker_color=[LEVEL_COLORS[l] for l in levels], customdata=[LEVEL_NAMES[l] for l in levels],
        hovertemplate="%{x}<br>%{customdata}: %{y} per kWh<extra></extra>"))
    fig.update_yaxes(title="Cost per kWh", range=[0, 3.6])
    fig.update_xaxes(tickangle=-60)
    fig.update_layout(title="Simulated time-of-use tariff", bargap=0.12)
    return style(fig, 300, legend=False)


def page_overview() -> None:
    b = get_bundle()
    page_header(
        "Smart household energy scheduling",
        "A three-stage pipeline on real smart-meter data: a Random Forest flags demand levels, an LSTM forecasts "
        "the next hour, and a Deep Q-Network decides when to run a flexible appliance so that it avoids the "
        "expensive evening peak without waiting too long.")
    st.markdown('<span class="pill">SDG 7 · Affordable and Clean Energy</span>'
                '<span class="pill">UCI household power data, 2006 to 2010</span>'
                '<span class="pill">Simulated time-of-use tariff</span>', unsafe_allow_html=True)
    st.write("")

    res = summarize(evaluate_all("test"))
    none, rule, dqn = res.loc["No scheduling"], res.loc["Fixed rule"], res.loc["DQN agent"]
    st.subheader("Headline result on the held-out test period")
    cols = st.columns(4)
    cols[0].markdown(kpi("Cost vs no scheduling", f"-{pct_drop(none['Mean cost'], dqn['Mean cost']):.1f}%",
                         f"{dqn['Mean cost']:.2f} against {none['Mean cost']:.2f} per task"), unsafe_allow_html=True)
    cols[1].markdown(kpi("Cost vs fixed rule", f"-{pct_drop(rule['Mean cost'], dqn['Mean cost']):.1f}%",
                         f"{dqn['Mean cost']:.2f} against {rule['Mean cost']:.2f} per task", "#f59e0b"),
                     unsafe_allow_html=True)
    cols[2].markdown(kpi("Average delay", f"{dqn['Average delay (h)']:.2f} h",
                         f"fixed rule waits {rule['Average delay (h)']:.2f} h", "#6366f1"), unsafe_allow_html=True)
    n_ep = len(evaluate_all("test")) // len(POLICIES)
    cols[3].markdown(kpi("Test episodes", f"{n_ep:,}",
                         f"{len(split_dates('test'))} days × 24 arrival hours", "#38bdf8"), unsafe_allow_html=True)

    st.write("")
    st.subheader("The pipeline")
    hourly = b.hourly
    test_rf = hourly[(hourly["split"] == "test")].dropna(subset=["actual_class", "predicted_class"])
    _, macro, _ = class_report(test_rf["actual_class"].astype(int).to_numpy(),
                               test_rf["predicted_class"].astype(int).to_numpy())
    test_l = hourly[(hourly["split"] == "test")].dropna(subset=["predicted_kw"])
    fm = forecast_metrics(test_l[C.TARGET_COL].to_numpy(), test_l["predicted_kw"].to_numpy())
    c1, c2, c3 = st.columns(3)
    c1.markdown(f'<div class="stage"><div class="tag">Stage 1 · Classification</div><h4>Random Forest</h4>'
                f'<div class="big">{macro["Accuracy"] * 100:.1f}% accuracy</div>'
                f'<div class="small">Macro F1 {macro["F1"]:.3f}. Predicts whether the next hour will be Low, Medium '
                f'or High demand, using 17 calendar, lag and rolling-average features.</div></div>',
                unsafe_allow_html=True)
    c2.markdown(f'<div class="stage" style="--accent:#a78bfa"><div class="tag" style="color:#a78bfa">Stage 2 · '
                f'Forecasting</div><h4>LSTM</h4><div class="big">{fm["MAE"]:.3f} kW MAE</div>'
                f'<div class="small">RMSE {fm["RMSE"]:.3f} kW, MAPE {fm["MAPE"]:.1f}%. Forecasts next-hour '
                f'consumption from the last 24 hours and the time of day.</div></div>', unsafe_allow_html=True)
    c3.markdown(f'<div class="stage"><div class="tag">Stage 3 · Optimisation</div><h4>Deep Q-Network</h4>'
                f'<div class="big">{dqn["Mean cost"]:.2f} mean cost</div>'
                f'<div class="small">Reads the forecast, the demand class and the tariff, and each hour chooses '
                f'to run the task or delay it by one hour, up to {C.MAX_DELAY_HOURS} hours.</div></div>',
                unsafe_allow_html=True)

    st.write("")
    left, right = st.columns([1.1, 1])
    with left:
        show(tariff_figure(), "overview_tariff")
        st.caption(f"Peak {min(C.PEAK_HOURS):02d}:00 to {max(C.PEAK_HOURS) + 1:02d}:00 costs {C.TARIFF['peak']}, "
                   f"off-peak {min(C.OFFPEAK_HOURS):02d}:00 to {max(C.OFFPEAK_HOURS) + 1:02d}:00 costs "
                   f"{C.TARIFF['offpeak']}, other hours {C.TARIFF['normal']} (a simulated assumption).")
    with right:
        fig = go.Figure()
        for name in POLICIES:
            fig.add_bar(x=[name], y=[res.loc[name, "Mean cost"]], marker_color=POLICY_COLORS[name], name=name,
                        text=[f"{res.loc[name, 'Mean cost']:.2f}"], textposition="outside")
        fig.update_yaxes(title="Mean cost per task", range=[0, res["Mean cost"].max() * 1.2])
        fig.update_layout(title="Mean cost per task, test split")
        show(style(fig, 300, legend=False), "overview_cost")
        st.caption("Lower is better. Open Policy Comparison for peak load, delay and a breakdown by arrival hour.")

    h = b.hourly
    st.info(f"Data: {len(h):,} hourly readings from {h[C.TIMESTAMP_COL].min():%d %b %Y} to "
            f"{h[C.TIMESTAMP_COL].max():%d %b %Y} (train {int((h['split'] == 'train').sum()):,}, validation "
            f"{int((h['split'] == 'val').sum()):,}, test {int((h['split'] == 'test').sum()):,} hours, split "
            f"chronologically). Start with the Scheduler Lab to see single decisions.", icon="📊")


def timeline_figure(env: HouseholdEnv, day: int, date: pd.Timestamp, arrival: int, results: dict) -> go.Figure:
    D = env.data
    d = int(env.days[day])
    start, end = max(0, arrival - 6), min(47, arrival + C.MAX_DELAY_HOURS + 6)
    hs = list(range(start, end + 1))
    ts = [date + pd.Timedelta(hours=h) for h in hs]
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.84, 0.16], vertical_spacing=0.03)

    shapes = []
    for h, t in zip(hs, ts):
        lvl = tariff_level(h % 24)
        if lvl != "normal":
            shapes.append(dict(type="rect", xref="x", yref="paper", x0=t, x1=t + pd.Timedelta(hours=1), y0=0, y1=1,
                               fillcolor=LEVEL_FILL[lvl], line_width=0, layer="below"))
    t_arr = date + pd.Timedelta(hours=arrival)
    shapes.append(dict(type="line", xref="x", yref="paper", x0=t_arr, x1=t_arr, y0=0, y1=1,
                       line=dict(color="#e2e8f0", width=1.5, dash="dash")))

    load = [D.load[d, h] for h in hs]
    fig.add_trace(go.Scatter(x=ts, y=load, name="Actual load", line=dict(color="#e2e8f0", width=2.4, shape="hv"),
                             fill="tozeroy", fillcolor="rgba(226,232,240,.08)",
                             hovertemplate="%{y:.2f} kW"), row=1, col=1)
    fc_ts = [t + pd.Timedelta(hours=1) for t in ts]
    fig.add_trace(go.Scatter(x=fc_ts, y=[D.fc[d, h] for h in hs], name="LSTM forecast (made one hour earlier)",
                             line=dict(color="#a78bfa", width=2, dash="dot", shape="hv"),
                             hovertemplate="%{y:.2f} kW"), row=1, col=1)

    ymax = max(load + [D.fc[d, h] for h in hs]) + 2.0
    for i, name in enumerate(POLICIES):
        _, info = results[name]
        h_run = arrival + info["delay_hours"]
        fig.add_trace(go.Scatter(
            x=[date + pd.Timedelta(hours=h_run, minutes=30)], y=[D.load[d, h_run] + env.task_kw + 0.45 * i],
            mode="markers", name=f"{name} runs here", marker=dict(symbol="triangle-down", size=15,
            color=POLICY_COLORS[name], line=dict(color="#0b1220", width=1.5)),
            hovertemplate=f"{name}: run at {fmt_time(date, h_run)}<extra></extra>"), row=1, col=1)

    cls = [int(D.cls[d, h]) for h in hs]
    fig.add_trace(go.Bar(x=[t + pd.Timedelta(hours=1, minutes=30) for t in ts], y=[1] * len(hs),
                         width=3600 * 1000 * 0.94, marker_color=[CLASS_COLORS[c] for c in cls],
                         text=[CLASS_NAMES[c][0] for c in cls], textposition="inside",
                         textfont=dict(color="#0b1220"), name="RF class of next hour", showlegend=False,
                         hovertext=[f"RF predicts {CLASS_NAMES[c]} demand for the next hour" for c in cls],
                         hoverinfo="text"), row=2, col=1)
    fig.update_layout(shapes=shapes, bargap=0)
    fig.add_annotation(x=t_arr, y=1.0, yref="paper", text="Task arrives", showarrow=False, yanchor="bottom",
                       font=dict(color="#e2e8f0", size=12))
    fig.update_yaxes(title="kW", range=[0, ymax], row=1, col=1)
    fig.update_yaxes(visible=False, row=2, col=1)
    fig.update_xaxes(range=[ts[0], ts[-1] + pd.Timedelta(hours=1)], tickformat="%a %H:%M", row=2, col=1)
    fig.update_layout(hovermode="x")
    return style(fig, 560)


def page_lab() -> None:
    b = get_bundle()
    agent = get_agent()
    page_header("Scheduler Lab",
                "Pick a day and the hour a flexible task arrives. The three policies decide when to run it; "
                "open the DQN's reasoning to see the Q-values behind each choice.")

    ctrl, main = st.columns([1, 3.2], gap="large")
    with ctrl:
        split = st.radio("Data split", ["test", "val", "train"], horizontal=True,
                         help="The DQN is judged on the test split; train and validation days are seen in training.")
        dates = split_dates(split)
        n_days = len(dates)
        key_day, key_arr = f"lab_day_{split}", f"lab_arrival_{split}"

        def randomize(k_day=key_day, k_arr=key_arr, n=n_days):
            rng = np.random.default_rng()
            st.session_state[k_day] = int(rng.integers(n))
            st.session_state[k_arr] = int(rng.integers(24))

        st.button("🎲  Random scenario", on_click=randomize, type="primary")
        day = st.selectbox("Day", range(n_days), key=key_day,
                           format_func=lambda i: dates[i].strftime("%a %d %b %Y"))
        arrival = st.slider("Task arrives at (hour)", 0, 23, key=key_arr, value=20,
                            format="%02d:00")
        task_kw = st.slider("Task power (kW)", 0.5, 3.0, 2.0, 0.5,
                            help="The DQN was trained with a 2 kW task; other values only rescale cost and peak load.")
        st.caption(f"Comfort window: the task must run within {C.MAX_DELAY_HOURS} hours of arrival.")

    env = make_env(split, task_kw)
    date = dates[day]
    results = {}
    for name, pol in policy_map(agent).items():
        results[name] = run_episode(env, pol, day, arrival, agent if name == "DQN agent" else None)

    with main:
        cols = st.columns(3)
        for col, name in zip(cols, POLICIES):
            steps, info = results[name]
            when = fmt_time(date, arrival + info["delay_hours"])
            lvl = info["tariff_level"]
            forced = " · forced by the comfort limit" if info["forced"] else ""
            col.markdown(
                f'<div class="policy-card" style="--accent:{POLICY_COLORS[name]}"><div class="name">{name}</div>'
                f'<div class="when">{when}</div><div class="meta">{chip(LEVEL_NAMES[lvl] + " tariff", LEVEL_COLORS[lvl])}'
                f'<br>Delay {info["delay_hours"]} h{forced}<br>Cost <b>{info["cost"]:.2f}</b> · '
                f'reward {info["episode_return"]:.2f}</div></div>', unsafe_allow_html=True)

        c_none, c_rule, c_dqn = (results[n][1]["cost"] for n in POLICIES)
        save_none, save_rule = c_none - c_dqn, c_rule - c_dqn
        if save_none > 1e-9 or save_rule > 1e-9:
            st.success(f"On this scenario the DQN saves {save_none:.2f} against no scheduling "
                       f"({pct_drop(c_none, c_dqn):.0f}%) and {save_rule:.2f} against the fixed rule.", icon="💡")
        elif abs(save_none) < 1e-9 and abs(save_rule) < 1e-9:
            st.info("All three policies pay the same here: no hour inside the comfort window is cheaper than the "
                    "arrival hour, so waiting would only add delay.", icon="ℹ️")
        else:
            st.warning("The DQN pays more than a baseline on this scenario. It optimises the average over "
                       "all scenarios, including the delay and demand-class penalties.", icon="⚠️")

        show(timeline_figure(env, day, date, arrival, results), "lab_timeline")
        st.caption("Red band: peak tariff. Blue band: off-peak tariff. Triangles mark when each policy starts the "
                   "task. The strip below shows the Random Forest's class (L, M, H) for each hour.")

        with st.expander("🧠  Inside the DQN: how it decides", expanded=True):
            steps, info = results["DQN agent"]
            labels = {i: f"Step {i + 1}: {fmt_time(date, s['abs_hour']).split(', ')[1]}" for i, s in enumerate(steps)}
            pick = st.radio("Decision step", list(labels), format_func=labels.get, horizontal=True,
                            key=f"lab_step_{split}")
            s = steps[pick]
            idx = env.state_index
            obs = s["obs"]
            q = s["q"]
            left, right = st.columns([1.2, 1])
            with left:
                state_rows = [
                    ("Hour of day", f"{obs[idx['hour']] * 23:.0f}:00"),
                    ("Day type", "Weekend" if obs[idx["day_type"]] > 0.5 else "Weekday"),
                    ("Current load", f"{obs[idx['current_load']] * env.data.load_max:.2f} kW"),
                    ("LSTM forecast, next hour", f"{obs[idx['forecast_kw']] * env.data.load_max:.2f} kW"),
                    ("RF class, next hour", CLASS_NAMES[int(round(obs[idx["demand_class"]] * 2))]),
                    ("Tariff", LEVEL_NAMES[["offpeak", "normal", "peak"][int(round(obs[idx["tariff_level"]] * 2))]]),
                    ("Hours already delayed", f"{obs[idx['delays_used']] * C.MAX_DELAY_HOURS:.0f}"
                     if "delays_used" in idx else "n/a"),
                ]
                show_df(pd.DataFrame(state_rows, columns=["State feature", "Value"]).set_index("State feature"))
            with right:
                chosen = int(np.argmax(q))
                fig = go.Figure(go.Bar(
                    x=["Run now", "Delay one hour"], y=q,
                    marker_color=[ACCENT if i == chosen else "#475569" for i in range(2)],
                    text=[f"{v:.2f}" for v in q], textposition="outside"))
                fig.update_yaxes(title="Q-value (expected reward)", range=[min(q.min() * 1.25, -0.5), 0.6])
                fig.update_layout(title="What the network expects from each action")
                show(style(fig, 300, legend=False), f"lab_q_{split}_{pick}")
            forced_last = info["forced"] and pick == len(steps) - 1
            verdict = ("Runs the task now" if s["action"] == 0 else "Delays one hour")
            if forced_last:
                verdict = "Comfort limit reached: the task is forced to run"
            st.markdown(f"**Decision:** {verdict}. A higher Q-value means a better expected outcome, "
                        "including later costs and the penalty for each hour of delay.")

        with st.expander("Hour-by-hour table"):
            rows = []
            for i, st_ in enumerate(results["DQN agent"][0]):
                o, hh = st_["obs"], st_["abs_hour"]
                rows.append({"Time": fmt_time(date, hh),
                             "Tariff": LEVEL_NAMES[tariff_level(hh % 24)],
                             "RF class": CLASS_NAMES[int(env.data.cls[env.days[day], hh])],
                             "Load (kW)": round(float(env.data.load[env.days[day], hh]), 2),
                             "Forecast (kW)": round(float(env.data.fc[env.days[day], hh]), 2),
                             "Q run": round(float(st_["q"][0]), 2), "Q delay": round(float(st_["q"][1]), 2),
                             "Action": "Run" if st_["action"] == 0 or i == len(results["DQN agent"][0]) - 1 else "Delay"})
            show_df(pd.DataFrame(rows).set_index("Time"))


def page_forecast() -> None:
    b = get_bundle()
    h = b.hourly
    page_header("Forecast & Classes",
                "How well the LSTM predicts the next hour's consumption and how well the Random Forest labels it "
                "as Low, Medium or High demand.")
    split = st.radio("Data split", ["test", "val", "train"], horizontal=True, key="fc_split")
    sub = h[h["split"] == split].dropna(subset=["predicted_kw"]).reset_index(drop=True)
    y, p = sub[C.TARGET_COL].to_numpy(), sub["predicted_kw"].to_numpy()
    persist = h[C.TARGET_COL].shift(1).reindex(sub.index.map(lambda i: h.index[h[C.TIMESTAMP_COL] == sub.loc[i, C.TIMESTAMP_COL]][0]))
    full = forecast_metrics(y, p)
    naive = forecast_metrics(y, persist.to_numpy())

    st.subheader("LSTM next-hour forecast")
    c = st.columns(4)
    c[0].metric("MAE", f"{full['MAE']:.3f} kW", f"{full['MAE'] - naive['MAE']:+.3f} vs previous hour",
                delta_color="inverse")
    c[1].metric("RMSE", f"{full['RMSE']:.3f} kW", f"{full['RMSE'] - naive['RMSE']:+.3f} vs previous hour",
                delta_color="inverse")
    c[2].metric("MAPE", f"{full['MAPE']:.1f}%", f"{full['MAPE'] - naive['MAPE']:+.1f} pts vs previous hour",
                delta_color="inverse")
    c[3].metric("Hours evaluated", f"{len(sub):,}")

    d_min, d_max = sub[C.TIMESTAMP_COL].min().date(), sub[C.TIMESTAMP_COL].max().date()
    g1, g2, g3 = st.columns([1.2, 1, 1.4])
    start = g1.date_input("Window start", value=d_min, min_value=d_min, max_value=d_max, key=f"fc_start_{split}")
    days = g2.slider("Window length (days)", 1, 14, 5, key="fc_days")
    show_naive = g3.checkbox("Show previous-hour baseline", value=False)
    t0 = pd.Timestamp(start)
    win = sub[(sub[C.TIMESTAMP_COL] >= t0) & (sub[C.TIMESTAMP_COL] < t0 + pd.Timedelta(days=days))]

    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, row_heights=[0.72, 0.14, 0.14], vertical_spacing=0.025)
    fig.add_trace(go.Scatter(x=win[C.TIMESTAMP_COL], y=win[C.TARGET_COL], name="Actual",
                             line=dict(color="#e2e8f0", width=2)), row=1, col=1)
    fig.add_trace(go.Scatter(x=win[C.TIMESTAMP_COL], y=win["predicted_kw"], name="LSTM forecast",
                             line=dict(color="#a78bfa", width=2, dash="dot")), row=1, col=1)
    if show_naive:
        base = h.set_index(C.TIMESTAMP_COL)[C.TARGET_COL].shift(1).reindex(win[C.TIMESTAMP_COL])
        fig.add_trace(go.Scatter(x=win[C.TIMESTAMP_COL], y=base.values, name="Previous hour",
                                 line=dict(color="#64748b", width=1.5, dash="dash")), row=1, col=1)
    rf_win = h[(h["split"] == split) & (h[C.TIMESTAMP_COL] >= t0) & (h[C.TIMESTAMP_COL] < t0 + pd.Timedelta(days=days))]
    for row, (col, title) in enumerate([("predicted_class", "RF predicted"), ("actual_class", "Actual class")], 2):
        vals = rf_win[col].fillna(1).astype(int).to_numpy()
        fig.add_trace(go.Bar(x=rf_win[C.TIMESTAMP_COL] + pd.Timedelta(hours=1, minutes=30), y=[1] * len(vals),
                             width=3600 * 1000 * 0.95, marker_color=[CLASS_COLORS[v] for v in vals],
                             hovertext=[f"{title}: {CLASS_NAMES[v]}" for v in vals], hoverinfo="text",
                             showlegend=False), row=row, col=1)
        fig.update_yaxes(visible=False, row=row, col=1)
    fig.update_yaxes(title="kW", row=1, col=1)
    fig.update_layout(bargap=0, hovermode="x")
    show(style(fig, 520), "fc_main")
    st.caption("Strips: colour of the demand class (blue Low, amber Medium, red High) of each hour. The Random "
               "Forest row shows its prediction, the row below the true class, so differences show up as mismatched "
               "colours.")

    m = full
    st.subheader("Where does the forecast miss?")
    left, right = st.columns(2)
    sub["hour"] = sub[C.TIMESTAMP_COL].dt.hour
    sub["abs_err"] = (sub["predicted_kw"] - sub[C.TARGET_COL]).abs()
    by_hour = sub.groupby("hour")["abs_err"].mean()
    fig = go.Figure(go.Bar(x=[f"{i:02d}" for i in by_hour.index], y=by_hour.values,
                           marker_color=["#ef4444" if i in C.PEAK_HOURS else "#6366f1" for i in by_hour.index],
                           hovertemplate="%{x}:00<br>MAE %{y:.3f} kW<extra></extra>"))
    fig.update_layout(title="Mean absolute error by hour of day (red: peak tariff hours)")
    fig.update_yaxes(title="MAE (kW)")
    with left:
        show(style(fig, 330, legend=False), "fc_by_hour")
    with right:
        fig = go.Figure(go.Histogram(x=(sub["predicted_kw"] - sub[C.TARGET_COL]), nbinsx=60,
                                     marker_color="#a78bfa"))
        fig.update_layout(title="Forecast error distribution (forecast minus actual)")
        fig.update_xaxes(title="Error (kW)")
        show(style(fig, 330, legend=False), "fc_hist")
    st.caption(f"MAPE of {m['MAPE']:.1f}% looks high because a third of all hours use under "
               f"0.38 kW, where a small absolute error is a large percentage (MAPE is computed only where actual "
               f"load exceeds 0.1 kW).")

    st.subheader("Random Forest demand classes")
    cls = h[h["split"] == split].dropna(subset=["actual_class", "predicted_class"])
    table, macro, cm = class_report(cls["actual_class"].astype(int).to_numpy(),
                                    cls["predicted_class"].astype(int).to_numpy())
    cc = st.columns(4)
    cc[0].metric("Accuracy", f"{macro['Accuracy'] * 100:.1f}%")
    cc[1].metric("Macro precision", f"{macro['Precision']:.3f}")
    cc[2].metric("Macro recall", f"{macro['Recall']:.3f}")
    cc[3].metric("Macro F1", f"{macro['F1']:.3f}")
    left, right = st.columns([1.1, 1])
    with left:
        normalize = st.toggle("Show row percentages", value=False, key="cm_norm")
        z = cm / cm.sum(axis=1, keepdims=True) * 100 if normalize else cm
        text = [[f"{v:.0f}%" if normalize else f"{int(v):,}" for v in row] for row in z]
        fig = go.Figure(go.Heatmap(z=z, x=CLASS_NAMES, y=CLASS_NAMES, colorscale="Teal", text=text,
                                   texttemplate="%{text}", showscale=False, textfont=dict(size=15),
                                   hovertemplate="Actual %{y}, predicted %{x}: %{text}<extra></extra>"))
        fig.update_yaxes(title="Actual class", autorange="reversed")
        fig.update_xaxes(title="Predicted class")
        fig.update_layout(title=f"Confusion matrix, {split} split", hovermode="closest")
        show(style(fig, 380, legend=False), "fc_cm")
    with right:
        st.markdown("**Per-class scores**")
        show_df(table.style.format({"Precision": "{:.2f}", "Recall": "{:.2f}", "F1": "{:.2f}", "Hours": "{:,.0f}"}))
        st.caption("Low and High are almost never confused with each other; most errors are between neighbouring "
                   "classes. Medium is the hardest class because it sits between two thresholds "
                   f"({C.CLASS_PERCENTILES[0]}th and {C.CLASS_PERCENTILES[1]}th percentiles of the training data).")


def page_comparison() -> None:
    page_header("Policy Comparison",
                "Every policy is run on every day and every arrival hour of the chosen split, so the numbers are "
                "averages over thousands of scenarios, not hand-picked examples.")
    split = st.radio("Evaluation split", ["test", "val"], horizontal=True, key="cmp_split",
                     help="Test is the official result. Validation was used to choose the DQN checkpoint.")
    df = evaluate_all(split)
    res = summarize(df)
    none, rule, dqn = res.loc["No scheduling"], res.loc["Fixed rule"], res.loc["DQN agent"]

    c = st.columns(5)
    metrics = [("Mean cost", "{:.2f}", True), ("Peak load (kW)", "{:.3f}", True), ("Peak-to-average ratio", "{:.3f}", True),
               ("Average delay (h)", "{:.2f}", True), ("Peak-hour runs (%)", "{:.1f}", True)]
    for col, (name, f, lower_better) in zip(c, metrics):
        diff = dqn[name] - rule[name]
        if abs(diff) < 1e-6:
            col.metric(name, f.format(dqn[name]), "same as fixed rule", delta_color="off")
        else:
            col.metric(name, f.format(dqn[name]), f"{diff:+.3g} vs fixed rule", delta_color="inverse")
    st.caption("Delta compares the DQN with the fixed rule; negative (green) is better for every metric shown. "
               "Delay is a comfort cost, so a lower value also means the user waits less.")

    tab_a, tab_b, tab_c = st.tabs(["Summary", "By arrival hour", "Where tasks run"])
    with tab_a:
        left, right = st.columns([1, 1.3])
        with left:
            metric = st.selectbox("Metric", list(res.columns), index=0)
            fig = go.Figure()
            for name in POLICIES:
                fig.add_bar(x=[name], y=[res.loc[name, metric]], marker_color=POLICY_COLORS[name], name=name,
                            text=[f"{res.loc[name, metric]:.3g}"], textposition="outside")
            fig.update_yaxes(title=metric)
            fig.update_layout(title=f"{metric}, {split} split")
            show(style(fig, 380, legend=False), f"cmp_bar_{metric}")
        with right:
            st.markdown("**All metrics**")
            show_df(res.style.format("{:.3f}").highlight_min(axis=0, subset=res.columns[:5], color="#12433a")
                    .highlight_max(axis=0, subset=["Mean reward"], color="#12433a"))
            gains = pd.DataFrame({
                "DQN vs no scheduling": [pct_drop(none[m], dqn[m]) for m in res.columns[:5]],
                "DQN vs fixed rule": [pct_drop(rule[m], dqn[m]) for m in res.columns[:5]],
            }, index=res.columns[:5])
            st.markdown("**Reduction achieved by the DQN (positive = lower than the baseline)**")
            show_df(gains.style.format("{:+.1f}%"))
            st.download_button("⬇️  Download per-episode results (CSV)", df.to_csv(index=False).encode(),
                               file_name=f"policy_episodes_{split}.csv", mime="text/csv")
    with tab_b:
        by = df.groupby(["policy", "arrival"])[["cost", "delay"]].mean().reset_index()
        fig = go.Figure()
        for name in POLICIES:
            d = by[by["policy"] == name]
            fig.add_trace(go.Scatter(x=d["arrival"], y=d["cost"], name=name, mode="lines+markers",
                                     line=dict(color=POLICY_COLORS[name], width=3, shape="hv" if False else "linear")))
        for hr in range(24):
            lvl = tariff_level(hr)
            if lvl != "normal":
                fig.add_vrect(x0=hr - 0.5, x1=hr + 0.5, fillcolor=LEVEL_FILL[lvl], line_width=0, layer="below")
        fig.update_xaxes(title="Hour the task arrives", dtick=2)
        fig.update_yaxes(title="Mean cost per task")
        fig.update_layout(title="Cost by arrival hour (red band: peak, blue band: off-peak)")
        show(style(fig, 420), "cmp_by_arrival")
        st.caption("All policies tie for tasks arriving before 18:00. The gap opens in the evening, where the DQN "
                   "waits into cheaper hours (after 23:00 the off-peak tariff starts at midnight).")
        fig = go.Figure()
        for name in POLICIES:
            d = by[by["policy"] == name]
            fig.add_trace(go.Bar(x=d["arrival"], y=d["delay"], name=name, marker_color=POLICY_COLORS[name]))
        fig.update_layout(barmode="group", title="Average delay by arrival hour (comfort cost)")
        fig.update_xaxes(title="Hour the task arrives", dtick=2)
        fig.update_yaxes(title="Delay (hours)")
        show(style(fig, 340), "cmp_delay")
    with tab_c:
        left, right = st.columns([1, 1.2])
        with left:
            share = (df.groupby("policy")["level"].value_counts(normalize=True).unstack(fill_value=0) * 100)
            fig = go.Figure()
            for lvl in ["offpeak", "normal", "peak"]:
                fig.add_bar(x=share.loc[POLICIES].index, y=share.loc[POLICIES, lvl] if lvl in share else [0, 0, 0],
                            name=LEVEL_NAMES[lvl], marker_color=LEVEL_COLORS[lvl])
            fig.update_layout(barmode="stack", title="Share of tasks run in each tariff level")
            fig.update_yaxes(title="% of tasks")
            show(style(fig, 400), "cmp_levels")
        with right:
            who = st.radio("Policy", POLICIES, index=2, horizontal=True, key="cmp_heat_policy")
            d = df[df["policy"] == who]
            mat = pd.crosstab(d["arrival"], d["run_hour"], normalize="index").reindex(
                index=range(24), columns=range(24), fill_value=0) * 100
            fig = go.Figure(go.Heatmap(z=mat.values, x=[f"{i:02d}" for i in range(24)], y=list(range(24)),
                                       colorscale="Teal", colorbar=dict(title="%"),
                                       hovertemplate="Arrives %{y}:00, runs %{x}:00: %{z:.0f}% of days<extra></extra>"))
            fig.update_xaxes(title="Hour the task runs")
            fig.update_yaxes(title="Hour the task arrives", autorange="reversed", dtick=2)
            fig.update_layout(title=f"{who}: when each arrival is run", hovermode="closest")
            show(style(fig, 400, legend=False), f"cmp_heat_{who}")


def page_training() -> None:
    page_header("Training", "How the DQN improved over 30,000 simulated episodes, and how the best checkpoint "
                            "was chosen on validation days.")
    log = pd.read_csv(LOG_PATH)
    agent = get_agent()
    val = log.dropna(subset=["val_return"])
    best = val.loc[val["val_return"].idxmax()]
    first, last = log[log["episode"] <= 1000]["train_return"].mean(), log[log["episode"] > len(log) - 10000]["train_return"].mean()
    n_params = sum(p.numel() for p in agent.q.parameters())

    c = st.columns(4)
    c[0].markdown(kpi("Episodes", f"{len(log):,}", "random day and arrival hour each time"), unsafe_allow_html=True)
    c[1].markdown(kpi("Reward, first 1,000", f"{first:.2f}", "mostly random exploration", "#94a3b8"), unsafe_allow_html=True)
    c[2].markdown(kpi("Reward, last 10,000", f"{last:.2f}", f"{last - first:+.2f} improvement", ACCENT), unsafe_allow_html=True)
    c[3].markdown(kpi("Best validation return", f"{best['val_return']:.3f}", f"at episode {int(best['episode']):,}",
                      "#6366f1"), unsafe_allow_html=True)
    st.write("")

    left, right = st.columns([3, 1])
    window = right.slider("Smoothing window (episodes)", 20, 2000, 500, step=20)
    show_raw = right.checkbox("Show every episode", value=False)
    show_eps = right.checkbox("Show epsilon (exploration)", value=True)
    show_val = right.checkbox("Show validation checkpoints", value=True)
    with left:
        fig = make_subplots(specs=[[{"secondary_y": True}]])
        if show_raw:
            fig.add_trace(go.Scattergl(x=log["episode"], y=log["train_return"], mode="markers", name="Episode reward",
                                       marker=dict(size=2.5, color="rgba(148,163,184,.25)")), secondary_y=False)
        fig.add_trace(go.Scatter(x=log["episode"], y=log["train_return"].rolling(window, min_periods=1).mean(),
                                 name=f"{window}-episode average", line=dict(color=ACCENT, width=3)), secondary_y=False)
        if show_val:
            fig.add_trace(go.Scatter(x=val["episode"], y=val["val_return"], mode="lines+markers",
                                     name="Validation return", line=dict(color="#6366f1", width=2),
                                     marker=dict(size=8)), secondary_y=False)
            fig.add_trace(go.Scatter(x=[best["episode"]], y=[best["val_return"]], mode="markers",
                                     name="Selected checkpoint", marker=dict(symbol="star", size=18, color="#fbbf24",
                                     line=dict(color="#0b1220", width=1))), secondary_y=False)
        if show_eps:
            fig.add_trace(go.Scatter(x=log["episode"], y=log["epsilon"], name="Epsilon",
                                     line=dict(color="#f59e0b", width=1.5, dash="dot")), secondary_y=True)
        fig.update_xaxes(title="Episode")
        fig.update_yaxes(title="Reward per episode", secondary_y=False)
        fig.update_yaxes(title="Epsilon", range=[0, 1.05], tickvals=[0, 0.25, 0.5, 0.75, 1.0],
                         secondary_y=True, showgrid=False)
        fig.update_layout(title="DQN training: reward per episode")
        style(fig, 500)
        fig.update_layout(margin=dict(l=10, r=10, t=95, b=10),
                          legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="left", x=0))
        show(fig, "train_curve")

    st.subheader("Setup")
    sig = inspect.signature(DQNAgent.__init__).parameters
    decay_ep = int(round((1 - 0.05) / max(1e-12, log["epsilon"].iloc[0] - log["epsilon"].iloc[1])))
    left, right = st.columns(2)
    with left:
        hp = pd.DataFrame({
            "Value": [f"{agent.state_dim} inputs, 128, 128, {agent.n_actions} outputs ({n_params:,} parameters)",
                      f"{sig['lr'].default:g} (Adam)", f"{sig['gamma'].default:g}",
                      f"{sig['batch_size'].default}", f"{sig['buffer_size'].default:,}",
                      f"every {sig['target_update'].default} learning steps",
                      f"1.0 to 0.05 over the first {decay_ep:,} episodes"]},
            index=["Network", "Learning rate", "Discount factor", "Batch size", "Replay buffer", "Target network",
                   "Exploration"])
        show_df(hp)
    with right:
        st.markdown(
            "- **Experience replay** breaks the correlation between consecutive steps.\n"
            "- A **target network** keeps the learning target stable between updates.\n"
            "- **Epsilon-greedy** exploration starts fully random and settles at 5%.\n"
            "- The checkpoint with the best **validation** return is kept; the test split is never used in training.")


def page_about() -> None:
    page_header("About the project",
                "AI-based smart energy consumption prediction and optimisation using machine learning and "
                "reinforcement learning. Introduction to Machine Learning (CSC-413), BS(IT) 7A, Bahria University "
                "Karachi Campus.")
    left, right = st.columns([1.3, 1], gap="large")
    with left:
        st.subheader("Problem")
        st.write("Household demand peaks in the evening, which raises bills and strains the grid. Fixed rules cannot "
                 "adapt to habits, seasons and tariffs, and a forecast alone does not decide what to do. The project "
                 "asks how machine learning can predict demand and how reinforcement learning can use those "
                 "predictions to schedule a flexible load so that cost falls without sacrificing comfort. It supports "
                 "SDG 7 (Affordable and Clean Energy), Target 7.3 on energy efficiency.")
        st.subheader("Method in three stages")
        st.markdown(
            "1. **Data and classification.** The UCI individual household electric power consumption data (one "
            "household, 2006 to 2010) is cleaned, resampled to hours and given calendar, lag and rolling features. "
            "A Random Forest predicts whether the next hour is Low, Medium or High demand (33rd and 66th "
            "percentiles of the training data).\n"
            "2. **Forecasting.** An LSTM predicts next-hour consumption in kW from the last 24 hours.\n"
            "3. **Optimisation.** A Deep Q-Network learns, in a simulated household with a time-of-use tariff, "
            "when to run one flexible task. Both earlier stages feed its state.")
        st.subheader("Limitations")
        st.markdown(
            "- The tariff, the single 2 kW one-hour task and the 3-hour comfort window are assumptions.\n"
            "- The reward cost depends only on the tariff hour, so a simple \"cheapest hour in the window\" rule would "
            "match the DQN's cost. The result shows the agent learns that behaviour, not that RL beats every rule.\n"
            "- No ablation measures how much the forecast and class inputs add.\n"
            "- One task per episode barely moves a day's peak load, so peak-load and peak-to-average gains are small "
            "(about 2%).\n"
            "- One household, one training run (seed 42), no confidence intervals.")
    with right:
        st.subheader("MDP definition")
        mdp = pd.DataFrame({"Design": [
            "hour, day type, current load, LSTM forecast, RF class, tariff level, task pending, hours already delayed",
            "0 = run now, 1 = delay one hour (forced to run after 3 hours)",
            "-(tariff × task kW + 1.0 if peak + 0.5 if High class) - 0.3 per hour of delay",
            "One task per episode on real daily load profiles, simulated tariff"]},
            index=["State (8 values)", "Actions", "Reward", "Episode"])
        show_df(mdp)
        st.subheader("Team")
        st.markdown("Ayesha Ismail · Ayesha Tahir · Tooba Subhan\n\nInstructor: Hajra Masood")
        st.subheader("Run it yourself")
        st.code("pip install -r requirements.txt\nstreamlit run app.py\npython -m src.evaluate", language="bash")
        st.link_button("Open the GitHub repository", REPO_URL)


# ---------------------------------------------------------------------------------- main
def main() -> None:
    st.markdown(CSS, unsafe_allow_html=True)
    missing = [f for f in REQUIRED if not Path(f).exists()]
    if missing:
        st.error("Some project files are missing, so the dashboard cannot start:\n\n"
                 + "\n".join(f"- `{m}`" for m in missing)
                 + "\n\nRun the notebooks and `python -m src.forecaster` / `python -m src.dqn_agent` first.")
        st.stop()

    with st.sidebar:
        st.markdown("### ⚡ Smart Energy Scheduler")
        st.caption("ML and RL for household load shifting")
        page = st.radio("Navigate", PAGES, label_visibility="collapsed")
        st.divider()
        st.markdown("**Tariff** (cost per kWh)")
        st.markdown(f"{chip('Peak ' + str(C.TARIFF['peak']), LEVEL_COLORS['peak'])} "
                    f"{chip('Normal ' + str(C.TARIFF['normal']), '#94a3b8')} "
                    f"{chip('Off-peak ' + str(C.TARIFF['offpeak']), LEVEL_COLORS['offpeak'])}",
                    unsafe_allow_html=True)
        st.caption(f"Peak {min(C.PEAK_HOURS)}:00 to {max(C.PEAK_HOURS) + 1}:00 · off-peak "
                   f"{min(C.OFFPEAK_HOURS)}:00 to {max(C.OFFPEAK_HOURS) + 1}:00 · comfort window "
                   f"{C.MAX_DELAY_HOURS} h")
        st.divider()
        st.link_button("GitHub repository", REPO_URL)
        if st.button("Clear cached results"):
            st.cache_data.clear()
            st.cache_resource.clear()
            st.rerun()

    {"🏠  Overview": page_overview, "🧪  Scheduler Lab": page_lab, "📈  Forecast & Classes": page_forecast,
     "⚖️  Policy Comparison": page_comparison, "🎓  Training": page_training, "📘  About": page_about}[page]()


main()
