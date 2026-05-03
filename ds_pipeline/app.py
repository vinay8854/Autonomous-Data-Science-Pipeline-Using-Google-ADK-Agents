"""
app.py
------
Streamlit UI for the Autonomous Multi-Agent Data Science Pipeline.
Features: Dataset upload, target selection, live pipeline progress,
EDA figures, model comparison charts, feature importance,
downloadable report, and memory explorer.
"""
import sys, os
# Ensure ds_pipeline/ is on the path when launched from parent dir
sys.path.insert(0, os.path.dirname(__file__))

import io
import time
import pandas as pd
import streamlit as st
import plotly.graph_objects as go

from dotenv import load_dotenv
load_dotenv()

from agents import RootAgent, PipelineResult
from memory.memory_store import MemoryStore
from memory.fingerprint import DataFingerprinter
from utils.report_builder import ReportBuilder

# ──────────────────────────────────────────────────────────────────────
# Page config
# ──────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="AutoML Pipeline | Vinay Sharma",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ──────────────────────────────────────────────────────────────────────
# Custom CSS — Premium Dark UI
# ──────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&family=JetBrains+Mono:wght@400;600&display=swap');

/* Global */
html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
    background-color: #0a0a0f;
    color: #e2e8f0;
}
.stApp { background: linear-gradient(135deg, #0a0a0f 0%, #0f0f1a 50%, #0a0f1a 100%); }

/* Sidebar */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0d0d1a 0%, #111128 100%);
    border-right: 1px solid #1e1e3a;
}
[data-testid="stSidebar"] * { color: #c4cfe8 !important; }

/* Cards */
.metric-card {
    background: linear-gradient(135deg, #13132a 0%, #1a1a35 100%);
    border: 1px solid #2d2d5e;
    border-radius: 12px;
    padding: 20px;
    margin: 8px 0;
    box-shadow: 0 4px 24px rgba(124, 58, 237, 0.08);
    transition: transform 0.2s ease, box-shadow 0.2s ease;
}
.metric-card:hover {
    transform: translateY(-2px);
    box-shadow: 0 8px 32px rgba(124, 58, 237, 0.18);
}
.metric-value { font-size: 2rem; font-weight: 800; color: #a78bfa; }
.metric-label { font-size: 0.85rem; color: #8892b0; margin-top: 4px; font-weight: 500; }

/* Header */
.hero-title {
    font-size: 2.4rem;
    font-weight: 800;
    background: linear-gradient(135deg, #a78bfa 0%, #60a5fa 50%, #34d399 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    line-height: 1.2;
}
.hero-subtitle {
    color: #8892b0;
    font-size: 1.05rem;
    margin-top: 6px;
    font-weight: 400;
}

/* Section headers */
.section-header {
    font-size: 1.3rem;
    font-weight: 700;
    color: #a78bfa;
    padding: 12px 0 6px;
    border-bottom: 2px solid #2d2d5e;
    margin-bottom: 16px;
}

/* Pipeline step log */
.log-entry {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.82rem;
    padding: 6px 12px;
    margin: 3px 0;
    border-radius: 6px;
    background: #111128;
    border-left: 3px solid #7c3aed;
    color: #c4cfe8;
}
.log-entry.done    { border-left-color: #22c55e; color: #86efac; }
.log-entry.error   { border-left-color: #ef4444; color: #fca5a5; }
.log-entry.memory  { border-left-color: #60a5fa; color: #93c5fd; }
.log-entry.warning { border-left-color: #f59e0b; color: #fcd34d; }

/* Badges */
.badge {
    display: inline-block;
    padding: 3px 10px;
    border-radius: 20px;
    font-size: 0.75rem;
    font-weight: 600;
    margin: 2px;
}
.badge-purple { background: #4c1d95; color: #e9d5ff; border: 1px solid #7c3aed; }
.badge-green  { background: #14532d; color: #86efac; border: 1px solid #22c55e; }
.badge-blue   { background: #1e3a5f; color: #93c5fd; border: 1px solid #3b82f6; }
.badge-gold   { background: #451a03; color: #fcd34d; border: 1px solid #f59e0b; }

/* Insight blocks */
.insight-block {
    background: #13132a;
    border: 1px solid #2d2d5e;
    border-radius: 10px;
    padding: 14px 18px;
    margin: 8px 0;
    font-size: 0.92rem;
    line-height: 1.6;
    color: #c4cfe8;
}

/* Buttons */
.stButton > button {
    background: linear-gradient(135deg, #7c3aed, #4f46e5) !important;
    color: white !important;
    border: none !important;
    border-radius: 10px !important;
    padding: 12px 30px !important;
    font-weight: 600 !important;
    font-size: 1rem !important;
    transition: all 0.3s ease !important;
    box-shadow: 0 4px 15px rgba(124, 58, 237, 0.3) !important;
}
.stButton > button:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 8px 25px rgba(124, 58, 237, 0.5) !important;
}

/* File uploader */
[data-testid="stFileUploader"] {
    background: #13132a !important;
    border: 2px dashed #3d3d7e !important;
    border-radius: 12px !important;
    padding: 10px !important;
}

/* Progress / spinner */
.stProgress > div > div { background-color: #7c3aed !important; }

/* Tabs */
.stTabs [data-baseweb="tab"] {
    background: #13132a;
    border-radius: 8px 8px 0 0;
    color: #8892b0;
    font-weight: 500;
}
.stTabs [aria-selected="true"] {
    background: linear-gradient(135deg, #2d1c6e, #1e3a5f) !important;
    color: #a78bfa !important;
}

/* Scrollbar */
::-webkit-scrollbar { width: 6px; height: 6px; }
::-webkit-scrollbar-track { background: #0a0a0f; }
::-webkit-scrollbar-thumb { background: #3d3d7e; border-radius: 3px; }

/* Dataframe */
[data-testid="stDataFrame"] { border: 1px solid #2d2d5e; border-radius: 8px; }
</style>
""", unsafe_allow_html=True)


# ──────────────────────────────────────────────────────────────────────
# Session State Init
# ──────────────────────────────────────────────────────────────────────
for key, default in {
    "result": None,
    "df": None,
    "dataset_name": "",
    "pipeline_log": [],
    "report_md": "",
    "running": False,
}.items():
    if key not in st.session_state:
        st.session_state[key] = default


# ──────────────────────────────────────────────────────────────────────
# Sidebar
# ──────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style="text-align:center; padding: 10px 0 20px;">
        <div style="font-size:2.5rem;">🤖</div>
        <div style="font-size:1.1rem; font-weight:700; color:#a78bfa; margin-top:6px;">AutoML Pipeline</div>
        <div style="font-size:0.78rem; color:#8892b0; margin-top:4px;">Autonomous Multi-Agent System</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("### 🏗️ Architecture")
    for agent_name, icon, desc in [
        ("Root Agent",         "🎯", "Orchestrates pipeline"),
        ("Preprocessor",       "🛠️", "Cleaning & encoding"),
        ("EDA Agent",          "📊", "Statistical analysis"),
        ("Strategy Brain",     "🧠", "Groq LLM selection"),
        ("Model Trainer",      "⚡", "5-Fold CV training"),
        ("Memory Store",       "💾", "Persistent strategies"),
    ]:
        st.markdown(
            f'<div style="font-size:0.82rem; padding:5px 0; color:#c4cfe8;">'
            f'{icon} <b>{agent_name}</b><br>'
            f'<span style="color:#8892b0; font-size:0.75rem; margin-left:20px;">{desc}</span>'
            f'</div>',
            unsafe_allow_html=True
        )

    st.markdown("---")
    # Memory explorer
    memory = MemoryStore()
    mem_count = memory.count()
    st.markdown(f"### 💾 Memory Store")
    st.markdown(
        f'<div class="badge badge-{"green" if mem_count > 0 else "purple"}">'
        f'{mem_count} strateg{"ies" if mem_count != 1 else "y"} stored</div>',
        unsafe_allow_html=True
    )

    if mem_count > 0:
        if st.button("🗑️ Clear Memory", use_container_width=True):
            memory.clear()
            st.success("Memory cleared.")
            st.rerun()
        with st.expander("📋 View stored strategies"):
            for k, v in memory.get_all().items():
                st.markdown(
                    f"**{k[:8]}...** — {v.get('dataset_hint', 'N/A')}\n\n"
                    f"`Model: {v.get('model_name')}` | `{v.get('metrics', {})}`"
                )

    st.markdown("---")
    st.markdown(
        '<div style="font-size:0.75rem; color:#8892b0; text-align:center;">'
        'Bachelor\'s Thesis · IIIT Pune<br>Vinay Sharma · MIS 112215199<br>'
        '<span style="color:#a78bfa;">Powered by Groq · Llama-3</span>'
        '</div>',
        unsafe_allow_html=True
    )


# ──────────────────────────────────────────────────────────────────────
# Main Area
# ──────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero-title">🤖 Autonomous Multi-Agent Data Science Pipeline</div>
<div class="hero-subtitle">
    End-to-end ML automation with evolving memory · Powered by Groq Llama-3 · Google ADK Architecture
</div>
""", unsafe_allow_html=True)

st.markdown("---")

# ── Upload Section ─────────────────────────────────────────────────────
col_upload, col_config = st.columns([1.4, 1])

with col_upload:
    st.markdown('<div class="section-header">📁 Upload Dataset</div>', unsafe_allow_html=True)
    uploaded = st.file_uploader(
        "Drop a CSV file here",
        type=["csv"],
        help="Upload any tabular CSV dataset for classification or regression",
        label_visibility="collapsed",
    )

with col_config:
    st.markdown('<div class="section-header">⚙️ Configuration</div>', unsafe_allow_html=True)
    if uploaded:
        try:
            df_preview = pd.read_csv(uploaded)
            st.session_state.df = df_preview
            st.session_state.dataset_name = uploaded.name
            uploaded.seek(0)

            target_col = st.selectbox(
                "🎯 Target Column",
                options=df_preview.columns.tolist(),
                index=len(df_preview.columns) - 1,
                help="Select the column you want to predict",
            )
            user_query = st.text_input(
                "💬 Describe your goal",
                placeholder="e.g. Predict passenger survival",
                help="Natural language task description (used as context hint)",
            )
        except Exception as e:
            st.error(f"Could not read CSV: {e}")
            target_col, user_query = None, ""
    else:
        st.info("👆 Upload a CSV to begin")
        target_col, user_query = None, ""

# ── Dataset Preview ────────────────────────────────────────────────────
if st.session_state.df is not None:
    df = st.session_state.df
    st.markdown("---")

    # Metric cards
    fp_tmp = DataFingerprinter().extract(df, target_col)
    c1, c2, c3, c4, c5 = st.columns(5)
    for col_widget, val, label in [
        (c1, df.shape[0],             "Total Rows"),
        (c2, df.shape[1],             "Total Columns"),
        (c3, int(df.isnull().sum().sum()), "Missing Cells"),
        (c4, fp_tmp.get("n_numeric", 0),   "Numeric Cols"),
        (c5, fp_tmp.get("n_categorical",0),"Categorical"),
    ]:
        with col_widget:
            st.markdown(
                f'<div class="metric-card">'
                f'<div class="metric-value">{val}</div>'
                f'<div class="metric-label">{label}</div>'
                f'</div>',
                unsafe_allow_html=True
            )

    with st.expander("🔍 Preview Dataset (first 10 rows)", expanded=False):
        st.dataframe(df.head(10), use_container_width=True)

    st.markdown("---")

    # ── Run Button ─────────────────────────────────────────────────────
    run_col, _ = st.columns([1, 3])
    with run_col:
        run_btn = st.button(
            "🚀 Run Autonomous Pipeline",
            use_container_width=True,
            disabled=st.session_state.running or target_col is None,
        )

# ──────────────────────────────────────────────────────────────────────
# Pipeline Execution
# ──────────────────────────────────────────────────────────────────────
if "run_btn" in dir() and run_btn and not st.session_state.running:
    st.session_state.running = True
    st.session_state.result = None
    st.session_state.pipeline_log = []

    st.markdown('<div class="section-header">⚡ Pipeline Execution</div>', unsafe_allow_html=True)
    log_container = st.empty()
    progress_bar  = st.progress(0, text="Initializing pipeline...")

    STEPS = ["Fingerprint", "Memory", "Preprocessing", "EDA", "Strategy", "Training", "Memory", "Done"]
    step_counter = [0]

    def status_callback(step: str, msg: str):
        st.session_state.pipeline_log.append((step, msg))
        idx = step_counter[0]
        pct = min(int((idx + 1) / len(STEPS) * 100), 100)
        progress_bar.progress(pct, text=f"[{step}] {msg[:80]}")
        step_counter[0] += 1

        # Render live log
        log_html = ""
        for s, m in st.session_state.pipeline_log:
            css_class = (
                "done"    if "✅" in m or "🎉" in m else
                "error"   if "❌" in m else
                "memory"  if s == "Memory" else
                "warning" if "⚠️" in m else
                ""
            )
            log_html += f'<div class="log-entry {css_class}">[{s}] {m}</div>'
        log_container.markdown(log_html, unsafe_allow_html=True)

    try:
        agent   = RootAgent()
        result  = agent.run(
            df=st.session_state.df,
            target_col=target_col,
            user_query=user_query or "",
            status_callback=status_callback,
        )
        st.session_state.result = result

        # Build report
        report_md = ReportBuilder().build(result, st.session_state.dataset_name)
        st.session_state.report_md = report_md

        progress_bar.progress(100, text="✅ Pipeline complete!")
        st.success("🎉 Pipeline completed successfully!")

    except Exception as e:
        st.error(f"💥 Pipeline failed: {e}")
        import traceback
        st.code(traceback.format_exc())

    finally:
        st.session_state.running = False


# ──────────────────────────────────────────────────────────────────────
# Results Display
# ──────────────────────────────────────────────────────────────────────
if st.session_state.result is not None:
    result: PipelineResult = st.session_state.result
    st.markdown("---")
    st.markdown('<div class="hero-title" style="font-size:1.8rem;">📋 Pipeline Results</div>', unsafe_allow_html=True)

    # Winner banner
    if result.training and result.training.get("winner"):
        winner = result.training["winner"]
        m = winner.get("metrics", {})
        metric_badges = " ".join(
            f'<span class="badge badge-gold">{k}: {v}</span>'
            for k, v in m.items()
        )
        strategy_source = result.strategy.get("source", "llm").upper()
        src_badge_class = "badge-green" if strategy_source == "MEMORY" else "badge-purple"

        st.markdown(f"""
        <div class="metric-card" style="border-color:#7c3aed; background: linear-gradient(135deg, #1a0d3a 0%, #1a1a35 100%);">
            <div style="display:flex; align-items:center; gap:12px; flex-wrap:wrap;">
                <div style="font-size:1.5rem;">🏆</div>
                <div>
                    <div style="font-size:1.1rem; font-weight:700; color:#e9d5ff;">Winning Model: {winner['name']}</div>
                    <div style="margin-top:6px;">{metric_badges}</div>
                </div>
                <div style="margin-left:auto;">
                    <span class="badge {src_badge_class}">Strategy: {strategy_source}</span>
                    {'<span class="badge badge-green">💾 Saved to Memory</span>' if result.memory_saved else ''}
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

    # ── Tabs ───────────────────────────────────────────────────────────
    tab_eda, tab_models, tab_insights, tab_report = st.tabs([
        "📊 EDA & Visualizations",
        "🏆 Model Results",
        "🔍 Insights",
        "📄 Full Report",
    ])

    # ── Tab 1: EDA ─────────────────────────────────────────────────────
    with tab_eda:
        figs = result.eda.get("figures", {})

        if "missing_bar" in figs:
            st.plotly_chart(figs["missing_bar"], use_container_width=True)

        if "target_dist" in figs:
            col_a, col_b = st.columns(2)
            with col_a:
                st.plotly_chart(figs["target_dist"], use_container_width=True)
            if "correlation_heatmap" in figs:
                with col_b:
                    st.plotly_chart(figs["correlation_heatmap"], use_container_width=True)
        elif "correlation_heatmap" in figs:
            st.plotly_chart(figs["correlation_heatmap"], use_container_width=True)

        if "distributions" in figs:
            st.plotly_chart(figs["distributions"], use_container_width=True)

    # ── Tab 2: Models ──────────────────────────────────────────────────
    with tab_models:
        t_figs = result.training.get("figures", {}) if result.training else {}

        if "comparison_chart" in t_figs:
            st.plotly_chart(t_figs["comparison_chart"], use_container_width=True)

        if "feature_importance" in t_figs:
            st.plotly_chart(t_figs["feature_importance"], use_container_width=True)

        # All results table
        if result.training and result.training.get("all_results"):
            st.markdown('<div class="section-header">📊 Leaderboard</div>', unsafe_allow_html=True)
            all_res = result.training["all_results"]
            winner_name = result.training.get("winner", {}).get("name", "")

            for r in sorted(all_res, key=lambda x: x.get("cv_mean", 0), reverse=True):
                is_winner = r["name"] == winner_name
                badge = '🏆 ' if is_winner else ''
                m_str = " · ".join(f"{k}={v}" for k, v in r.get("metrics", {}).items() if k != "error")
                bg = "#1a0d3a" if is_winner else "#111128"
                border = "#7c3aed" if is_winner else "#2d2d5e"
                st.markdown(
                    f'<div class="metric-card" style="background:{bg}; border-color:{border};">'
                    f'<b>{badge}{r["name"]}</b> &nbsp;|&nbsp; '
                    f'CV: <code>{r.get("cv_mean", 0):.4f} ± {r.get("cv_std", 0):.4f}</code>'
                    f'&nbsp;|&nbsp; {m_str}'
                    f'</div>',
                    unsafe_allow_html=True
                )

    # ── Tab 3: Insights ────────────────────────────────────────────────
    with tab_insights:
        col_left, col_right = st.columns(2)

        with col_left:
            st.markdown('<div class="section-header">🔍 EDA Insights</div>', unsafe_allow_html=True)
            for ins in result.eda.get("insights", []):
                st.markdown(f'<div class="insight-block">{ins}</div>', unsafe_allow_html=True)

            st.markdown('<div class="section-header">🛠️ Preprocessing Steps</div>', unsafe_allow_html=True)
            for step in result.preprocessing.get("steps", []):
                st.markdown(f'<div class="insight-block">→ {step}</div>', unsafe_allow_html=True)

        with col_right:
            st.markdown('<div class="section-header">🧠 Strategy Summary</div>', unsafe_allow_html=True)
            strategy = result.strategy
            src = strategy.get("source", "llm")
            sim = result.memory_matches[0]["similarity"] if result.memory_matches else None
            hint = result.memory_matches[0]["entry"].get("dataset_hint","") if result.memory_matches else ""

            st.markdown(
                f'<div class="insight-block">'
                f'<b>Source:</b> <span class="badge badge-{"green" if src=="memory" else "purple"}">{src.upper()}</span>'
                f'{f"<br><b>Memory Similarity:</b> {sim:.2%}" if sim else ""}'
                f'{f"<br><b>Matched Dataset:</b> {hint}" if hint else ""}'
                f'<br><br>{strategy.get("strategy_summary", "")}'
                f'</div>',
                unsafe_allow_html=True
            )

            st.markdown('<div class="section-header">📋 Candidate Models</div>', unsafe_allow_html=True)
            for m in strategy.get("recommended_models", []):
                hp = ", ".join(f"{k}={v}" for k, v in m.get("hyperparams", {}).items())
                st.markdown(
                    f'<div class="insight-block">'
                    f'<b>{m["name"]}</b><br>'
                    f'<span style="color:#8892b0;">{m.get("reason","")}</span><br>'
                    f'<code style="font-size:0.78rem; color:#a78bfa;">{hp}</code>'
                    f'</div>',
                    unsafe_allow_html=True
                )

            # Pipeline execution log
            if st.session_state.pipeline_log:
                st.markdown('<div class="section-header">📟 Execution Log</div>', unsafe_allow_html=True)
                log_md = "\n".join(f"- `[{s}]` {m}" for s, m in st.session_state.pipeline_log)
                st.markdown(log_md)

    # ── Tab 4: Report ──────────────────────────────────────────────────
    with tab_report:
        if st.session_state.report_md:
            st.markdown(st.session_state.report_md)
            st.download_button(
                label="📥 Download Report (.md)",
                data=st.session_state.report_md,
                file_name=f"automl_report_{st.session_state.dataset_name}.md",
                mime="text/markdown",
                use_container_width=False,
            )

# ──────────────────────────────────────────────────────────────────────
# Empty State
# ──────────────────────────────────────────────────────────────────────
elif st.session_state.df is None:
    st.markdown("""
    <div style="text-align:center; padding: 60px 20px;">
        <div style="font-size:5rem; margin-bottom:20px;">🤖</div>
        <div style="font-size:1.4rem; font-weight:600; color:#a78bfa; margin-bottom:12px;">
            Upload a CSV to start the autonomous pipeline
        </div>
        <div style="color:#8892b0; font-size:0.95rem; max-width:500px; margin:auto; line-height:1.8;">
            The system will automatically fingerprint your data, query memory for similar strategies,
            run preprocessing, EDA, model selection via Groq LLM, and train the best model —
            all without human intervention.
        </div>
        <div style="margin-top:30px; display:flex; justify-content:center; gap:12px; flex-wrap:wrap;">
            <span class="badge badge-purple">📊 EDA</span>
            <span class="badge badge-blue">🛠️ Preprocessing</span>
            <span class="badge badge-purple">🧠 Groq LLM</span>
            <span class="badge badge-green">💾 Memory</span>
            <span class="badge badge-gold">⚡ 5-Fold CV</span>
        </div>
    </div>
    """, unsafe_allow_html=True)
