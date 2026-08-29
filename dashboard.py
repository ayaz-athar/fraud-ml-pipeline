"""
Streamlit ML Monitoring Dashboard for Fraud Detection Pipeline.
Three Core Tabs + Alert Center:
  1. Model Performance: Rolling accuracy, precision, recall, F1, and ROC-AUC over time.
  2. Data Drift: Color-coded KS-test & PSI drift scores per feature with alert thresholds.
  3. Live Predictions: Interactive audit log of recent requests with multi-attribute filtering.
"""

import os
import sys
from pathlib import Path

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import json
from datetime import datetime
import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.config import load_config
from monitoring.logger import get_logs_dataframe, CSV_PATH
from monitoring.drift_detection import DriftDetector
from monitoring.performance_tracker import DEFAULT_HISTORY_PATH, run_tracker_pipeline
from monitoring.alerts import AlertManager

# -----------------------------------------------------------------------------
# 1. Page Configuration & Custom Theme Styling
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Fraud ML Pipeline & Drift Monitor",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    /* Metric Cards */
    .metric-card {
        background-color: #1e293b;
        border: 1px solid #334155;
        border-radius: 10px;
        padding: 16px 20px;
        margin-bottom: 15px;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1);
    }
    .metric-title {
        color: #94a3b8;
        font-size: 13px;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    .metric-value {
        color: #ffffff;
        font-size: 26px;
        font-weight: 700;
        margin-top: 4px;
    }
    .metric-delta {
        font-size: 12px;
        font-weight: 600;
        margin-top: 4px;
    }
    .delta-green { color: #10b981; }
    .delta-red { color: #ef4444; }
    .delta-yellow { color: #f59e0b; }

    /* Badges */
    .badge-pill {
        display: inline-block;
        padding: 4px 12px;
        border-radius: 9999px;
        font-size: 12px;
        font-weight: 700;
        text-transform: uppercase;
    }
    .badge-healthy { background: rgba(16, 185, 129, 0.2); color: #34d399; border: 1px solid #10b981; }
    .badge-warning { background: rgba(245, 158, 11, 0.2); color: #fbbf24; border: 1px solid #f59e0b; }
    .badge-danger { background: rgba(239, 68, 68, 0.2); color: #f87171; border: 1px solid #ef4444; }
</style>
""", unsafe_allow_html=True)


# -----------------------------------------------------------------------------
# 2. Data Ingestion Helpers
# -----------------------------------------------------------------------------
@st.cache_data(ttl=60)
def load_performance_data():
    """Load rolling window performance history."""
    if DEFAULT_HISTORY_PATH.exists():
        df = pd.read_csv(DEFAULT_HISTORY_PATH)
        if "window_start" in df.columns:
            df["window_start"] = pd.to_datetime(df["window_start"])
        return df
    return pd.DataFrame()


@st.cache_data(ttl=30)
def load_logs_data():
    """Load prediction inference logs from SQLite / CSV."""
    df = get_logs_dataframe()
    if df.empty and os.path.exists(str(CSV_PATH)):
        df = pd.read_csv(CSV_PATH)
    if not df.empty and "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df


@st.cache_data(ttl=120)
def load_reference_data():
    """Load baseline training transactions."""
    config = load_config()
    if os.path.exists(str(config.raw_data_path)):
        return pd.read_csv(config.raw_data_path)
    return pd.DataFrame()


def load_alerts_log(max_lines: int = 50) -> list:
    """Read recent incident lines from monitoring/alerts.log."""
    log_path = PROJECT_ROOT / "monitoring" / "alerts.log"
    if log_path.exists():
        with open(str(log_path), "r", encoding="utf-8") as f:
            lines = [line.strip() for line in f.readlines() if line.strip()]
            return lines[-max_lines:]
    return []


# -----------------------------------------------------------------------------
# 3. Sidebar System Overview
# -----------------------------------------------------------------------------
config = load_config()

with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/shield.png", width=64)
    st.title("Fraud ML Control Hub")
    st.caption("XGBoost + SMOTE Pipeline Monitor")
    st.divider()

    st.markdown("### ⚙️ Pipeline Specifications")
    st.markdown(f"**Model:** `XGBClassifier`")
    st.markdown(f"**Sampling:** `SMOTE (25% Ratio)`")
    st.markdown(f"**Threshold:** `{config.default_threshold:.2f}`")
    st.markdown(f"**KS Alpha:** `{config.monitoring_params.get('thresholds', {}).get('ks_alpha', 0.05)}`")
    st.markdown(f"**PSI Warning:** `{config.monitoring_params.get('thresholds', {}).get('psi_warning', 0.10)}`")
    st.markdown(f"**Min F1 Target:** `{config.alert_thresholds.get('min_f1_score', 0.92)}`")
    st.divider()

    st.markdown("### 🚨 Incident Actions")
    if st.button("🚨 Run Health & Alert Check", width="stretch", key="btn_run_alerts"):
        with st.spinner("Evaluating drift & performance thresholds..."):
            manager = AlertManager(config=config)
            res = manager.run_check()
            st.session_state["alert_check_result"] = res
            st.session_state["alert_check_time"] = datetime.now().strftime("%H:%M:%S")
            st.cache_data.clear()

    # Display Alert Result in Sidebar
    if "alert_check_result" in st.session_state:
        res = st.session_state["alert_check_result"]
        check_time = st.session_state.get("alert_check_time", "")
        status = res.get("status", "UNKNOWN")
        n_breaches = res.get("total_breaches", 0)

        if status == "CRITICAL":
            st.error(f"🔴 **CRITICAL ALERT**\n\n**{n_breaches} breach(es)** detected.\n\nLogged to `alerts.log`\n\n_{check_time}_")
        elif status == "WARNING":
            st.warning(f"🟡 **WARNING**\n\n**{n_breaches} warning(s)** detected.\n\n_{check_time}_")
        else:
            st.success(f"🟢 **ALL HEALTHY**\n\nAll drift & performance metrics optimal.\n\n_{check_time}_")

        if st.button("✖ Clear Alert Banner", width="stretch", key="btn_clear_alerts"):
            del st.session_state["alert_check_result"]
            st.rerun()

    if st.button("🔄 Refresh Dashboard Data", width="stretch", key="btn_refresh_dash"):
        st.cache_data.clear()
        st.session_state["last_refreshed"] = datetime.now().strftime("%H:%M:%S")
        st.rerun()

    st.markdown("---")
    st.markdown("""
    <div style="font-size: 12px; font-weight: 700; color: #94a3b8; text-transform: uppercase; letter-spacing: 0.5px; margin-bottom: 8px;">
        👨‍💻 Author & Developer
    </div>
    <div style="display: flex; gap: 10px; margin-bottom: 10px;">
        <a href="https://github.com/ayaz-athar" target="_blank" style="text-decoration: none; display: inline-flex; align-items: center; gap: 6px; background-color: #24292e; color: #ffffff; padding: 6px 12px; border-radius: 6px; font-size: 12px; font-weight: 600; border: 1px solid #475569;">
            <img src="https://cdn.jsdelivr.net/gh/devicons/devicon/icons/github/github-original.svg" width="14" style="filter: invert(1);"/> GitHub
        </a>
        <a href="https://linkedin.com/in/ayazathar" target="_blank" style="text-decoration: none; display: inline-flex; align-items: center; gap: 6px; background-color: #0077b5; color: #ffffff; padding: 6px 12px; border-radius: 6px; font-size: 12px; font-weight: 600;">
            <img src="https://cdn.jsdelivr.net/gh/devicons/devicon/icons/linkedin/linkedin-plain.svg" width="14" style="filter: invert(1);"/> LinkedIn
        </a>
    </div>
    <div style="color: #64748b; font-size: 11px;">
        App Version 1.0.0 • Python 3.14 • <b>Ayaz Athar</b>
    </div>
    """, unsafe_allow_html=True)


# -----------------------------------------------------------------------------
# 4. Main Dashboard Header
# -----------------------------------------------------------------------------
st.title("🛡️ Production Fraud ML Monitoring & Drift Dashboard")
st.markdown("Real-time monitoring of model accuracy, feature drift alerts, and live transaction risk scoring.")

# Prominent Banner if Alert Check Result Active
if "alert_check_result" in st.session_state:
    res = st.session_state["alert_check_result"]
    status = res.get("status", "UNKNOWN")
    n_breaches = res.get("total_breaches", 0)
    breaches = res.get("breaches", [])

    if status == "CRITICAL":
        st.error(f"### 🚨 System Health Check Result: CRITICAL ({n_breaches} Breaches Detected)")
    elif status == "WARNING":
        st.warning(f"### ⚠️ System Health Check Result: WARNING ({n_breaches} Issues Detected)")
    else:
        st.success("### 🟢 System Health Check Result: HEALTHY (All Metrics Within Normal Limits)")

    if breaches:
        with st.expander("🔍 View Detected Breach Details", expanded=True):
            for b in breaches:
                lvl = b.get("level", "WARNING")
                cat = b.get("category", "N/A")
                msg = b.get("message", "")
                if lvl == "CRITICAL":
                    st.markdown(f"- 🔴 **[{cat}]** {msg}")
                else:
                    st.markdown(f"- 🟡 **[{cat}]** {msg}")

# Alert Log Drawer
recent_alerts = load_alerts_log(max_lines=5)
if recent_alerts:
    has_crit = any("[CRITICAL]" in l for l in recent_alerts)
    with st.expander(f"{'🔴 Alert Incident Center: Recent Breaches' if has_crit else '🔔 Alert Log: Recent System Notifications'}", expanded=False):
        for line in reversed(recent_alerts):
            if "[CRITICAL]" in line:
                st.error(line)
            elif "[WARNING]" in line:
                st.warning(line)
            else:
                st.info(line)

tab1, tab2, tab3 = st.tabs([
    "📈 Model Performance",
    "📊 Data Drift & Stability",
    "⚡ Live Predictions & Audit"
])


# =============================================================================
# TAB 1: MODEL PERFORMANCE OVER TIME
# =============================================================================
with tab1:
    st.subheader("Rolling Window Performance Over Time")
    st.caption("Evaluates accuracy, precision, recall (fraud catch rate), F1, and ROC-AUC over rolling time windows as ground truth labels arrive.")

    df_perf = load_performance_data()

    if df_perf.empty:
        st.warning("⚠️ No performance history found in `monitoring/performance_history.csv`.")
        if st.button("▶️ Generate Rolling Performance from Dataset", key="btn_gen_perf"):
            with st.spinner("Simulating delayed ground-truth arrival and calculating rolling metrics..."):
                run_tracker_pipeline(window="7D", step="3D")
                st.cache_data.clear()
                st.rerun()
    else:
        # Top KPI Cards
        latest = df_perf.iloc[-1]
        prev = df_perf.iloc[-2] if len(df_perf) > 1 else latest

        col1, col2, col3, col4, col5 = st.columns(5)

        with col1:
            f1_delta = latest["f1_score"] - prev["f1_score"]
            delta_class = "delta-green" if f1_delta >= 0 else "delta-red"
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-title">F1-Score (Latest)</div>
                <div class="metric-value">{latest['f1_score']:.4f}</div>
                <div class="metric-delta {delta_class}">Δ {f1_delta:+.4f} vs prev window</div>
            </div>
            """, unsafe_allow_html=True)

        with col2:
            roc_val = latest['roc_auc'] if pd.notna(latest['roc_auc']) else 1.0
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-title">ROC-AUC</div>
                <div class="metric-value">{roc_val:.4f}</div>
                <div class="metric-delta delta-green">Optimal discrimination</div>
            </div>
            """, unsafe_allow_html=True)

        with col3:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-title">Recall (Catch Rate)</div>
                <div class="metric-value">{latest['recall']*100:.1f}%</div>
                <div class="metric-delta delta-green">{int(latest['true_positives'])} of {int(latest['true_fraud_count'])} frauds intercepted</div>
            </div>
            """, unsafe_allow_html=True)

        with col4:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-title">Precision</div>
                <div class="metric-value">{latest['precision']*100:.1f}%</div>
                <div class="metric-delta delta-green">Low false customer friction</div>
            </div>
            """, unsafe_allow_html=True)

        with col5:
            status_style = "badge-healthy" if latest['status'] == "OPTIMAL" else ("badge-warning" if latest['status'] == "WARNING" else "badge-danger")
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-title">Health Status</div>
                <div style="margin-top: 8px;">
                    <span class="badge-pill {status_style}">{latest['status']}</span>
                </div>
                <div class="metric-delta" style="color:#94a3b8; margin-top:8px;">{len(df_perf)} time windows tracked</div>
            </div>
            """, unsafe_allow_html=True)

        # Plotly Time-Series Line Charts
        st.markdown("#### Performance Metric Trajectories")

        # Multi-select for metrics
        available_metrics = ["f1_score", "recall", "precision", "roc_auc", "accuracy", "pr_auc"]
        selected_metrics = st.multiselect(
            "Select metrics to display on chart:",
            options=available_metrics,
            default=["f1_score", "recall", "precision", "roc_auc"]
        )

        if selected_metrics:
            x_axis = "window_start" if "window_start" in df_perf.columns else "window"
            
            fig = go.Figure()
            colors = {
                "f1_score": "#38bdf8",
                "recall": "#10b981",
                "precision": "#f59e0b",
                "roc_auc": "#a855f7",
                "accuracy": "#ec4899",
                "pr_auc": "#6366f1"
            }

            for metric in selected_metrics:
                fig.add_trace(go.Scatter(
                    x=df_perf[x_axis],
                    y=df_perf[metric],
                    mode="lines+markers",
                    name=metric.upper().replace("_", "-"),
                    line=dict(color=colors.get(metric, "#ffffff"), width=3),
                    marker=dict(size=6),
                    hovertemplate=f"<b>%{{x}}</b><br>{metric.upper()}: %{{y:.4f}}<extra></extra>"
                ))

            fig.update_layout(
                template="plotly_dark",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(30,41,59,0.5)",
                yaxis=dict(title="Metric Score", range=[0.80, 1.02], gridcolor="#334155"),
                xaxis=dict(title="Time Window", gridcolor="#334155"),
                hovermode="x unified",
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                height=420,
                margin=dict(l=20, r=20, t=30, b=20)
            )
            st.plotly_chart(fig, width="stretch")

        # Dual-Axis Sample Volume & Fraud Counts
        st.markdown("#### Transaction Volume & Fraud Prevalence per Window")
        
        fig_vol = make_subplots(specs=[[{"secondary_y": True}]])
        fig_vol.add_trace(
            go.Bar(
                x=df_perf[x_axis],
                y=df_perf["sample_count"],
                name="Total Transactions",
                marker_color="#334155",
                opacity=0.85
            ),
            secondary_y=False
        )
        fig_vol.add_trace(
            go.Scatter(
                x=df_perf[x_axis],
                y=df_perf["true_fraud_count"],
                name="Confirmed Fraud Count",
                mode="lines+markers",
                line=dict(color="#ef4444", width=3),
                marker=dict(size=7, color="#ef4444")
            ),
            secondary_y=True
        )

        fig_vol.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(30,41,59,0.5)",
            height=340,
            hovermode="x unified",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            margin=dict(l=20, r=20, t=30, b=20)
        )
        fig_vol.update_yaxes(title_text="Total Volume", secondary_y=False, gridcolor="#334155")
        fig_vol.update_yaxes(title_text="Fraud Cases", secondary_y=True, showgrid=False)
        st.plotly_chart(fig_vol, width="stretch")

        # Performance History Table
        with st.expander("🔍 View Complete Performance History Log Table"):
            st.dataframe(df_perf, width="stretch")


# =============================================================================
# TAB 2: DATA DRIFT & STABILITY MONITORING
# =============================================================================
with tab2:
    st.subheader("Data & Feature Distribution Drift")
    st.caption("Compares baseline training distributions against incoming production inference requests using Scipy Two-Sample Kolmogorov-Smirnov (KS) tests and Population Stability Index (PSI).")

    ref_df = load_reference_data()
    curr_df = load_logs_data()

    if ref_df.empty:
        st.error("Baseline reference dataset not found at `data/raw/transactions.csv`. Run `data/generate_data.py` first.")
    elif curr_df.empty or len(curr_df) < 2:
        st.info("ℹ️ Insufficient production logs in `monitoring/logs.csv` to run live statistical drift analysis (minimum 2 samples required).")
        st.write("You can score a sample batch or query the `/predict` API to populate logs.")
        if st.button("🚀 Populate Sample Batch of Live Requests (50 records)", key="btn_pop_logs"):
            from src.predict import FraudPredictor
            pred = FraudPredictor(config)
            sample_df = ref_df.sample(n=50, random_state=123).reset_index(drop=True)
            for _, r in sample_df.iterrows():
                row_dict = r.to_dict()
                pred.predict_single(row_dict)
            st.cache_data.clear()
            st.rerun()
    else:
        # Run live drift detection
        detector = DriftDetector(config=config)
        report = detector.run_detection(ref_df, curr_df)
        summary = report["summary"]
        features = report["features"]

        # Health Banner & KPIs
        kpi1, kpi2, kpi3, kpi4 = st.columns(4)

        with kpi1:
            h_stat = summary["health_status"]
            h_class = "badge-healthy" if h_stat == "HEALTHY" else ("badge-warning" if h_stat == "WARNING_DRIFT" else "badge-danger")
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-title">System Drift Status</div>
                <div style="margin-top: 8px;">
                    <span class="badge-pill {h_class}">{h_stat.replace('_', ' ')}</span>
                </div>
                <div class="metric-delta" style="color:#94a3b8; margin-top:8px;">Threshold: {config.monitoring_params.get('thresholds', {}).get('psi_warning', 0.10)} PSI</div>
            </div>
            """, unsafe_allow_html=True)

        with kpi2:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-title">Drifted Features Count</div>
                <div class="metric-value">{summary['drifted_features_count']} <span style="font-size:16px; color:#94a3b8;">/ {summary['total_features_tested']}</span></div>
                <div class="metric-delta {'delta-red' if summary['drifted_features_count'] > 0 else 'delta-green'}">{summary['drift_share_pct']}% of feature set</div>
            </div>
            """, unsafe_allow_html=True)

        with kpi3:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-title">Production Request Samples</div>
                <div class="metric-value">{len(curr_df):,}</div>
                <div class="metric-delta delta-green">Logged in SQLite / CSV</div>
            </div>
            """, unsafe_allow_html=True)

        with kpi4:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-title">Baseline Reference Samples</div>
                <div class="metric-value">{len(ref_df):,}</div>
                <div class="metric-delta delta-green">Training Distribution</div>
            </div>
            """, unsafe_allow_html=True)

        # Horizontal Bar Chart of Drift Scores (PSI)
        st.markdown("#### Feature Drift Severity (Population Stability Index)")
        
        drift_rows = []
        for feat_name, f in features.items():
            drift_rows.append({
                "Feature": feat_name,
                "Type": f.get("type", "numerical"),
                "PSI": f.get("psi", 0.0),
                "KS_Stat": f.get("ks_statistic") or f.get("chi2_statistic", 0.0),
                "p_value": f.get("p_value", 1.0),
                "Status": f.get("status", "NO_DRIFT"),
                "Is_Drifted": f.get("is_drifted", False)
            })
        df_drift_table = pd.DataFrame(drift_rows).sort_values(by="PSI", ascending=True)

        color_map = {
            "NO_DRIFT": "#10b981",
            "WARNING": "#f59e0b",
            "DRIFT_DETECTED": "#ef4444"
        }

        fig_bar = px.bar(
            df_drift_table,
            x="PSI",
            y="Feature",
            orientation="h",
            color="Status",
            color_discrete_map=color_map,
            hover_data=["Type", "KS_Stat", "p_value", "Status"],
            title="Feature PSI Drift Index (Green: Stable < 0.10 | Yellow: Warning 0.10-0.25 | Red: Drift >= 0.25)"
        )
        fig_bar.add_vline(x=0.10, line_dash="dash", line_color="#f59e0b", annotation_text="Warning (0.10)")
        fig_bar.add_vline(x=0.25, line_dash="dash", line_color="#ef4444", annotation_text="Alert (0.25)")
        fig_bar.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(30,41,59,0.5)",
            height=380,
            margin=dict(l=20, r=20, t=40, b=20)
        )
        st.plotly_chart(fig_bar, width="stretch")

        # Feature Distribution Inspector (Deep Dive)
        st.markdown("#### 🔬 Single Feature Deep-Dive Comparison")
        selected_feature = st.selectbox(
            "Select a feature to compare Baseline vs Production distributions:",
            options=list(features.keys())
        )

        if selected_feature:
            feat_info = features[selected_feature]
            feat_type = feat_info.get("type", "numerical")

            col_chart, col_stat = st.columns([2, 1])

            with col_chart:
                if feat_type == "numerical":
                    fig_dist = go.Figure()
                    fig_dist.add_trace(go.Histogram(
                        x=ref_df[selected_feature].dropna(),
                        name="Baseline (Reference)",
                        opacity=0.6,
                        marker_color="#38bdf8",
                        histnorm="probability density"
                    ))
                    fig_dist.add_trace(go.Histogram(
                        x=curr_df[selected_feature].dropna(),
                        name="Live Production",
                        opacity=0.6,
                        marker_color="#f43f5e",
                        histnorm="probability density"
                    ))
                    fig_dist.update_layout(
                        barmode="overlay",
                        template="plotly_dark",
                        paper_bgcolor="rgba(0,0,0,0)",
                        plot_bgcolor="rgba(30,41,59,0.5)",
                        title=f"Distribution Overlay: {selected_feature}",
                        height=320,
                        margin=dict(l=20, r=20, t=30, b=20)
                    )
                    st.plotly_chart(fig_dist, width="stretch")
                else:
                    ref_vc = ref_df[selected_feature].value_counts(normalize=True).reset_index()
                    ref_vc.columns = ["Category", "Proportion"]
                    ref_vc["Source"] = "Baseline (Reference)"

                    curr_vc = curr_df[selected_feature].value_counts(normalize=True).reset_index()
                    curr_vc.columns = ["Category", "Proportion"]
                    curr_vc["Source"] = "Live Production"

                    df_cat_plot = pd.concat([ref_vc, curr_vc], ignore_index=True)
                    fig_cat = px.bar(
                        df_cat_plot,
                        x="Category",
                        y="Proportion",
                        color="Source",
                        barmode="group",
                        color_discrete_map={"Baseline (Reference)": "#38bdf8", "Live Production": "#f43f5e"},
                        title=f"Categorical Frequency: {selected_feature}"
                    )
                    fig_cat.update_layout(
                        template="plotly_dark",
                        paper_bgcolor="rgba(0,0,0,0)",
                        plot_bgcolor="rgba(30,41,59,0.5)",
                        height=320,
                        margin=dict(l=20, r=20, t=30, b=20)
                    )
                    st.plotly_chart(fig_cat, width="stretch")

            with col_stat:
                st.markdown("##### Statistical Summary")
                st.markdown(f"**Test Used:** `{feat_info.get('test_used', 'N/A')}`")
                st.markdown(f"**p-value:** `{feat_info.get('p_value', 1.0):.4e}`")
                st.markdown(f"**PSI Score:** `{feat_info.get('psi', 0.0):.4f}`")
                if feat_type == "numerical":
                    st.markdown(f"**Reference Mean:** `{feat_info.get('reference_stats', {}).get('mean', 'N/A')}`")
                    st.markdown(f"**Current Mean:** `{feat_info.get('current_stats', {}).get('mean', 'N/A')}`")
                    st.markdown(f"**Mean Shift:** `{feat_info.get('mean_shift_pct', 0.0):+0.2f}%`")
                st.markdown(f"**Drift Status:** `{feat_info.get('status', 'N/A')}`")

        # Full Drift Table View
        with st.expander("📋 View Complete Drift Analysis Details"):
            st.dataframe(df_drift_table, width="stretch")


# =============================================================================
# TAB 3: LIVE PREDICTIONS & AUDIT LOG
# =============================================================================
with tab3:
    st.subheader("Live Inference Log & Transaction Audit")
    st.caption("Inspect live scoring events logged in real time. Apply filters by decision, risk tier, merchant category, and probability thresholds.")

    df_logs = load_logs_data()

    if df_logs.empty:
        st.info("ℹ️ No predictions have been logged yet. Send requests to the `/predict` endpoint or score sample transactions.")
    else:
        # KPI summary
        total_logs = len(df_logs)
        fraud_flags = int((df_logs["is_fraud"] == 1).sum()) if "is_fraud" in df_logs.columns else 0
        avg_latency = df_logs["latency_ms"].mean() if "latency_ms" in df_logs.columns else 0.0

        p1, p2, p3, p4 = st.columns(4)
        with p1:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-title">Total Logged Requests</div>
                <div class="metric-value">{total_logs:,}</div>
                <div class="metric-delta delta-green">Persisted to SQLite + CSV</div>
            </div>
            """, unsafe_allow_html=True)

        with p2:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-title">Flagged Fraud Attempts</div>
                <div class="metric-value">{fraud_flags} <span style="font-size:16px; color:#94a3b8;">({fraud_flags/total_logs*100:.1f}%)</span></div>
                <div class="metric-delta {'delta-red' if fraud_flags > 0 else 'delta-green'}">Risk Alerts Generated</div>
            </div>
            """, unsafe_allow_html=True)

        with p3:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-title">Avg Latency</div>
                <div class="metric-value">{avg_latency:.2f} ms</div>
                <div class="metric-delta delta-green">Real-time processing</div>
            </div>
            """, unsafe_allow_html=True)

        with p4:
            high_risk_count = int((df_logs["risk_tier"] == "HIGH").sum()) if "risk_tier" in df_logs.columns else 0
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-title">High Risk Transactions</div>
                <div class="metric-value" style="color: {'#ef4444' if high_risk_count > 0 else '#10b981'};">{high_risk_count}</div>
                <div class="metric-delta">Score > 0.70</div>
            </div>
            """, unsafe_allow_html=True)

        # Filters Bar
        st.markdown("#### 🔍 Filter Logs")
        f_col1, f_col2, f_col3, f_col4 = st.columns(4)

        with f_col1:
            decision_opts = ["ALL"] + sorted(list(df_logs["decision"].dropna().unique())) if "decision" in df_logs.columns else ["ALL"]
            sel_decision = st.selectbox("Decision:", options=decision_opts)

        with f_col2:
            tier_opts = ["ALL"] + sorted(list(df_logs["risk_tier"].dropna().unique())) if "risk_tier" in df_logs.columns else ["ALL"]
            sel_tier = st.selectbox("Risk Tier:", options=tier_opts)

        with f_col3:
            merchant_opts = ["ALL"] + sorted(list(df_logs["merchant_category"].dropna().unique())) if "merchant_category" in df_logs.columns else ["ALL"]
            sel_merchant = st.selectbox("Merchant Category:", options=merchant_opts)

        with f_col4:
            min_prob, max_prob = st.slider("Probability Range:", 0.0, 1.0, (0.0, 1.0), step=0.01)

        # Apply Filters
        filtered_df = df_logs.copy()
        if sel_decision != "ALL" and "decision" in filtered_df.columns:
            filtered_df = filtered_df[filtered_df["decision"] == sel_decision]
        if sel_tier != "ALL" and "risk_tier" in filtered_df.columns:
            filtered_df = filtered_df[filtered_df["risk_tier"] == sel_tier]
        if sel_merchant != "ALL" and "merchant_category" in filtered_df.columns:
            filtered_df = filtered_df[filtered_df["merchant_category"] == sel_merchant]
        if "fraud_probability" in filtered_df.columns:
            filtered_df = filtered_df[(filtered_df["fraud_probability"] >= min_prob) & (filtered_df["fraud_probability"] <= max_prob)]

        st.markdown(f"**Showing {len(filtered_df)} of {total_logs} records**")

        # Visualization of Prediction Probabilities & Risk Distribution
        c_left, c_right = st.columns([2, 1])

        with c_left:
            if "fraud_probability" in filtered_df.columns:
                fig_hist = px.histogram(
                    filtered_df,
                    x="fraud_probability",
                    color="decision" if "decision" in filtered_df.columns else None,
                    nbins=25,
                    color_discrete_map={"APPROVED": "#10b981", "FRAUD_ALERT": "#ef4444"},
                    title="Inference Probability Distribution"
                )
                fig_hist.update_layout(
                    template="plotly_dark",
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(30,41,59,0.5)",
                    height=280,
                    margin=dict(l=20, r=20, t=30, b=20)
                )
                st.plotly_chart(fig_hist, width="stretch")

        with c_right:
            if "risk_tier" in filtered_df.columns:
                tier_counts = filtered_df["risk_tier"].value_counts().reset_index()
                tier_counts.columns = ["Risk Tier", "Count"]
                fig_pie = px.pie(
                    tier_counts,
                    names="Risk Tier",
                    values="Count",
                    color="Risk Tier",
                    color_discrete_map={"LOW": "#10b981", "MEDIUM": "#f59e0b", "HIGH": "#ef4444"},
                    hole=0.45,
                    title="Risk Tier Proportion"
                )
                fig_pie.update_layout(
                    template="plotly_dark",
                    paper_bgcolor="rgba(0,0,0,0)",
                    height=280,
                    margin=dict(l=20, r=20, t=30, b=20)
                )
                st.plotly_chart(fig_pie, width="stretch")

        # Display Dataframe
        display_columns = [c for c in [
            "timestamp", "amount", "merchant_category", "card_type",
            "device_trust_score", "fraud_probability", "is_fraud",
            "decision", "risk_tier", "latency_ms"
        ] if c in filtered_df.columns]

        st.dataframe(
            filtered_df[display_columns].sort_values(by="timestamp", ascending=False) if "timestamp" in filtered_df.columns else filtered_df[display_columns],
            width="stretch",
            height=350
        )

        # CSV Download Button
        csv_bytes = filtered_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="📥 Download Filtered Logs as CSV",
            data=csv_bytes,
            file_name=f"filtered_prediction_logs_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
            mime="text/csv",
            width="stretch"
        )
