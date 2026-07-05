"""
dashboard/app.py — JobPulse AI — Real-Time Job Market Analyzer
Premium Professional Dashboard
"""

import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from wordcloud import WordCloud
from datetime import datetime

import config
from db.database import load_jobs, _use_supabase, _use_postgres
from ml.trend_analyzer import top_skills, skill_demand_by_group, salary_distribution, cluster_job_categories
from ml.recommender import recommend_courses
from ml.salary_predictor import SalaryPredictor
from ml.job_matcher import JobMatcher
from ml.skill_trend_forecaster import estimate_skill_growth, skill_cooccurrence_matrix
from pipeline import run_pipeline

# ── Page Config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="JobPulse AI — Market Intelligence",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Premium CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;500;600;700;800&family=JetBrains+Mono:wght@400;500&display=swap');

*, *::before, *::after { box-sizing: border-box; }
* { font-family: 'Plus Jakarta Sans', sans-serif; }

.stApp {
    background:
        radial-gradient(ellipse 80% 50% at 20% -10%, rgba(120,80,255,0.12) 0%, transparent 60%),
        radial-gradient(ellipse 60% 40% at 80% 100%, rgba(0,200,150,0.08) 0%, transparent 60%),
        linear-gradient(160deg, #06060f 0%, #0a0b1e 40%, #080d1a 100%);
    color: #e2e8f0;
    min-height: 100vh;
}

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #08091a 0%, #06060f 100%) !important;
    border-right: 1px solid rgba(120,80,255,0.12) !important;
    box-shadow: 4px 0 30px rgba(0,0,0,0.4) !important;
}
[data-testid="stSidebar"] * { color: #c4cce0 !important; }

::-webkit-scrollbar { width: 6px; height: 6px; }
::-webkit-scrollbar-track { background: #06060f; }
::-webkit-scrollbar-thumb { background: rgba(120,80,255,0.4); border-radius: 3px; }

.logo-bar { display: flex; align-items: center; gap: 12px; padding: 6px 0 20px 0; }
.logo-icon {
    width: 40px; height: 40px;
    background: linear-gradient(135deg, #7c3aed, #2563eb);
    border-radius: 10px;
    display: flex; align-items: center; justify-content: center;
    font-size: 20px;
    box-shadow: 0 0 20px rgba(124,58,237,0.4);
}
.logo-text {
    font-size: 1.2rem; font-weight: 800;
    background: linear-gradient(90deg, #a78bfa, #60a5fa);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
}
.logo-sub {
    font-size: 0.7rem; color: #4a5280 !important;
    letter-spacing: 1.5px; text-transform: uppercase; margin-top: -2px;
}

.pill { display: inline-flex; align-items: center; gap: 6px; padding: 5px 12px; border-radius: 100px; font-size: 0.75rem; font-weight: 600; }
.pill-green { background: rgba(16,185,129,0.1); border: 1px solid rgba(16,185,129,0.3); color: #10b981 !important; }
.pill-yellow { background: rgba(245,158,11,0.1); border: 1px solid rgba(245,158,11,0.3); color: #f59e0b !important; }
.pill-dot { width: 7px; height: 7px; border-radius: 50%; animation: pulse-dot 2s infinite; }
.pill-dot-green { background: #10b981; box-shadow: 0 0 6px #10b981; }
.pill-dot-yellow { background: #f59e0b; box-shadow: 0 0 6px #f59e0b; }
@keyframes pulse-dot { 0%,100% { opacity:1; transform:scale(1); } 50% { opacity:0.5; transform:scale(0.8); } }

.stRadio > div { gap: 2px !important; }
.stRadio label { padding: 10px 14px !important; border-radius: 10px !important; color: #7a86a8 !important; font-size: 0.88rem !important; font-weight: 500 !important; transition: all 0.2s !important; }
.stRadio label:hover { background: rgba(120,80,255,0.08) !important; color: #c4cce0 !important; }
.stRadio [aria-checked="true"] label { background: linear-gradient(90deg,rgba(124,58,237,0.2),rgba(37,99,235,0.15)) !important; color: #a78bfa !important; border: 1px solid rgba(124,58,237,0.3) !important; }

.page-header {
    padding: 36px 40px 28px 40px;
    background: linear-gradient(120deg,rgba(124,58,237,0.08) 0%,rgba(37,99,235,0.06) 50%,rgba(16,185,129,0.04) 100%);
    border: 1px solid rgba(120,80,255,0.12);
    border-radius: 20px; margin-bottom: 28px;
    position: relative; overflow: hidden;
}
.page-header::before {
    content:''; position:absolute; top:-80px; right:-60px;
    width:320px; height:320px;
    background:radial-gradient(circle,rgba(124,58,237,0.15),transparent 70%);
    border-radius:50%; pointer-events:none;
}
.ph-eyebrow { font-size:0.7rem; font-weight:700; letter-spacing:2.5px; text-transform:uppercase; color:#7c3aed; margin-bottom:10px; display:flex; align-items:center; gap:8px; }
.ph-eyebrow::before { content:''; display:inline-block; width:24px; height:2px; background:linear-gradient(90deg,#7c3aed,#2563eb); border-radius:2px; }
.ph-title { font-size:2.4rem; font-weight:800; line-height:1.1; background:linear-gradient(120deg,#f1f5f9 30%,#a78bfa 65%,#60a5fa 100%); -webkit-background-clip:text; -webkit-text-fill-color:transparent; margin:0 0 12px 0; }
.ph-desc { font-size:0.95rem; color:#6b7a9e; max-width:620px; line-height:1.6; }

.kpi-row { display:grid; grid-template-columns:repeat(5,1fr); gap:14px; margin-bottom:28px; }
.kpi-card {
    background:linear-gradient(145deg,#0d0f22,#10132a);
    border:1px solid rgba(120,80,255,0.1); border-radius:16px;
    padding:22px 20px; position:relative; overflow:hidden;
    transition:all 0.3s cubic-bezier(0.4,0,0.2,1);
}
.kpi-card:hover { transform:translateY(-4px); border-color:rgba(120,80,255,0.35); box-shadow:0 16px 40px rgba(79,46,181,0.2); }
.kpi-card::after { content:''; position:absolute; bottom:0; left:0; right:0; height:2px; background:var(--kpi-color,linear-gradient(90deg,#7c3aed,#2563eb)); border-radius:0 0 16px 16px; }
.kpi-icon-wrap { width:38px; height:38px; border-radius:10px; background:var(--kpi-bg,rgba(124,58,237,0.15)); display:flex; align-items:center; justify-content:center; font-size:1.1rem; margin-bottom:16px; border:1px solid var(--kpi-border,rgba(124,58,237,0.2)); }
.kpi-value { font-size:2rem; font-weight:800; line-height:1; background:var(--kpi-color,linear-gradient(135deg,#a78bfa,#60a5fa)); -webkit-background-clip:text; -webkit-text-fill-color:transparent; margin-bottom:6px; font-family:'JetBrains Mono',monospace; }
.kpi-label { font-size:0.72rem; font-weight:600; color:#4a5280; text-transform:uppercase; letter-spacing:1.2px; }

.section-label { display:flex; align-items:center; gap:10px; margin:32px 0 18px 0; }
.section-label-line { flex:1; height:1px; background:linear-gradient(90deg,rgba(120,80,255,0.2),transparent); }
.section-label-text { font-size:0.7rem; font-weight:700; letter-spacing:2px; text-transform:uppercase; color:#6b7a9e; white-space:nowrap; }

.match-score-high   { font-size:1.9rem; font-weight:800; color:#10b981; font-family:'JetBrains Mono',monospace; text-align:center; }
.match-score-medium { font-size:1.9rem; font-weight:800; color:#f59e0b; font-family:'JetBrains Mono',monospace; text-align:center; }
.match-score-low    { font-size:1.9rem; font-weight:800; color:#f43f5e; font-family:'JetBrains Mono',monospace; text-align:center; }

.chip { display:inline-block; padding:3px 10px; border-radius:100px; font-size:0.72rem; font-weight:600; margin:2px; background:rgba(124,58,237,0.12); border:1px solid rgba(124,58,237,0.25); color:#a78bfa; }
.chip-gap { background:rgba(245,158,11,0.1); border-color:rgba(245,158,11,0.25); color:#f59e0b; }
.chip-have { background:rgba(16,185,129,0.1); border-color:rgba(16,185,129,0.25); color:#10b981; }

.pred-row { display:grid; grid-template-columns:repeat(4,1fr); gap:14px; margin:20px 0; }
.pred-card { background:linear-gradient(145deg,#0d0f22,#10132a); border:1px solid rgba(120,80,255,0.15); border-radius:14px; padding:22px 16px; text-align:center; transition:all 0.3s; }
.pred-card:hover { transform:translateY(-2px); border-color:rgba(120,80,255,0.35); }
.pred-label { font-size:0.68rem; font-weight:700; letter-spacing:1.5px; text-transform:uppercase; color:#4a5280; margin-bottom:10px; }
.pred-value { font-size:1.6rem; font-weight:800; color:#a78bfa; font-family:'JetBrains Mono',monospace; }
.pred-value-main { font-size:2rem; color:#818cf8; }
.pred-conf { font-size:0.75rem; color:#4a5280; margin-top:6px; }

.stTabs [data-baseweb="tab-list"] { background:rgba(13,15,34,0.8) !important; border:1px solid rgba(120,80,255,0.1) !important; border-radius:12px !important; padding:5px !important; gap:3px !important; }
.stTabs [data-baseweb="tab"] { border-radius:9px !important; color:#4a5280 !important; font-size:0.85rem !important; font-weight:600 !important; padding:9px 20px !important; }
.stTabs [aria-selected="true"] { background:linear-gradient(135deg,#4f1dc8,#1d4ed8) !important; color:#f1f5f9 !important; box-shadow:0 4px 12px rgba(79,29,200,0.35) !important; }

.stTextInput input { background:#0d0f22 !important; border:1px solid rgba(120,80,255,0.2) !important; border-radius:10px !important; color:#e2e8f0 !important; }
.stButton > button { background:linear-gradient(135deg,#5b21b6,#1d4ed8) !important; color:#f1f5f9 !important; border:none !important; border-radius:10px !important; padding:11px 28px !important; font-weight:700 !important; font-size:0.88rem !important; transition:all 0.3s !important; box-shadow:0 4px 15px rgba(91,33,182,0.3) !important; }
.stButton > button:hover { transform:translateY(-2px) !important; box-shadow:0 8px 25px rgba(91,33,182,0.45) !important; }
.stProgress > div > div { background:linear-gradient(90deg,#7c3aed,#2563eb,#10b981) !important; border-radius:100px !important; }
.streamlit-expanderHeader { background:rgba(13,15,34,0.8) !important; border:1px solid rgba(120,80,255,0.12) !important; border-radius:10px !important; color:#94a3b8 !important; font-weight:600 !important; }
[data-testid="metric-container"] { background:linear-gradient(145deg,#0d0f22,#10132a) !important; border:1px solid rgba(120,80,255,0.12) !important; border-radius:12px !important; padding:16px !important; }
[data-testid="metric-container"] label { color:#4a5280 !important; font-size:0.75rem !important; font-weight:700 !important; letter-spacing:1px !important; text-transform:uppercase !important; }
[data-testid="metric-container"] [data-testid="stMetricValue"] { color:#a78bfa !important; font-family:'JetBrains Mono',monospace !important; font-weight:800 !important; }
[data-testid="stDataFrame"] { border:1px solid rgba(120,80,255,0.12) !important; border-radius:12px !important; overflow:hidden !important; }
hr { border-color:rgba(120,80,255,0.08) !important; margin:24px 0 !important; }
</style>
""", unsafe_allow_html=True)

# ── Plotly Theme ──────────────────────────────────────────────────────────────
BG     = "rgba(13,15,34,0.0)"
GRID   = "rgba(120,80,255,0.06)"
LINE   = "rgba(120,80,255,0.15)"
TEXT   = "#6b7a9e"
COLORS = [
    "#7c3aed","#2563eb","#10b981","#f59e0b","#f43f5e",
    "#8b5cf6","#3b82f6","#34d399","#fbbf24","#fb7185",
    "#a78bfa","#60a5fa","#6ee7b7","#fde68a","#fda4af",
]
PT   = dict(paper_bgcolor=BG, plot_bgcolor=BG,
            font=dict(color=TEXT, family="Plus Jakarta Sans, sans-serif", size=12),
            colorway=COLORS)
AXIS = dict(gridcolor=GRID, linecolor=LINE, zerolinecolor=GRID,
            tickfont=dict(color=TEXT, size=11))

def pt(fig, h=420, title=None, **kw):
    xaxis = {**AXIS, **kw.pop("xaxis", {})}
    yaxis = {**AXIS, **kw.pop("yaxis", {})}
    opts  = dict(**PT, height=h, margin=dict(l=10,r=10,t=44 if title else 20,b=10),
                 xaxis=xaxis, yaxis=yaxis)
    if title:
        opts["title"] = dict(text=title, font=dict(color="#c4cce0", size=14, weight="bold"), x=0)
    fig.update_layout(**opts, **kw)
    return fig

def section(icon, text):
    st.markdown(f"""
    <div class="section-label">
        <span class="section-label-text">{icon} {text}</span>
        <div class="section-label-line"></div>
    </div>""", unsafe_allow_html=True)

def page_header(eyebrow, title, desc):
    st.markdown(f"""
    <div class="page-header">
        <div class="ph-eyebrow">{eyebrow}</div>
        <h1 class="ph-title">{title}</h1>
        <p class="ph-desc">{desc}</p>
    </div>""", unsafe_allow_html=True)

def kpi_row(cards):
    color_map = {
        "purple": ("linear-gradient(135deg,#a78bfa,#7c3aed)","rgba(124,58,237,0.15)","rgba(124,58,237,0.3)"),
        "blue":   ("linear-gradient(135deg,#60a5fa,#2563eb)","rgba(37,99,235,0.15)","rgba(37,99,235,0.3)"),
        "green":  ("linear-gradient(135deg,#34d399,#10b981)","rgba(16,185,129,0.15)","rgba(16,185,129,0.3)"),
        "amber":  ("linear-gradient(135deg,#fbbf24,#f59e0b)","rgba(245,158,11,0.15)","rgba(245,158,11,0.3)"),
        "rose":   ("linear-gradient(135deg,#fb7185,#f43f5e)","rgba(244,63,94,0.15)","rgba(244,63,94,0.3)"),
    }
    cols  = ["purple","blue","green","amber","rose"]
    html  = '<div class="kpi-row">'
    for i,(icon,val,label,_) in enumerate(cards):
        if not icon and not val:
            html += '<div class="kpi-card" style="opacity:0;pointer-events:none"></div>'
            continue
        c = cols[i % len(cols)]
        grad, bg, border = color_map[c]
        html += f"""
        <div class="kpi-card" style="--kpi-color:{grad};--kpi-bg:{bg};--kpi-border:{border}">
            <div class="kpi-icon-wrap">{icon}</div>
            <div class="kpi-value">{val}</div>
            <div class="kpi-label">{label}</div>
        </div>"""
    html += '</div>'
    st.markdown(html, unsafe_allow_html=True)

# ── Caching ───────────────────────────────────────────────────────────────────
@st.cache_data(ttl=600)
def get_data():
    try:
        return load_jobs()
    except Exception as e:
        st.warning(f"Database connection issue: {e.__class__.__name__}. "
                   "Check your Supabase project is active.")
        return pd.DataFrame()

@st.cache_resource
def get_salary_predictor(n):
    sp = SalaryPredictor()
    df = get_data()
    if not df.empty:
        sp.train(df)
    return sp

@st.cache_resource
def get_matcher(n):
    df = get_data()
    if df.empty:
        return None
    m = JobMatcher()
    m.fit(df)
    return m

def refresh():
    with st.spinner("⚡ Fetching live job market data..."):
        run_pipeline(offline=False)
    st.cache_data.clear()
    st.cache_resource.clear()

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div class="logo-bar">
        <div class="logo-icon">⚡</div>
        <div>
            <div class="logo-text">JobPulse AI</div>
            <div class="logo-sub">Market Intelligence</div>
        </div>
    </div>""", unsafe_allow_html=True)

    if _use_supabase():
        st.markdown('<span class="pill pill-green"><span class="pill-dot pill-dot-green"></span>Supabase Live</span>', unsafe_allow_html=True)
    else:
        st.markdown('<span class="pill pill-yellow"><span class="pill-dot pill-dot-yellow"></span>Local SQLite</span>', unsafe_allow_html=True)

    st.markdown("")
    if st.button("⚡ Fetch Live Data", use_container_width=True):
        refresh()
        st.session_state["last_refresh"] = datetime.now()
        st.rerun()

    if "last_refresh" not in st.session_state:
        st.session_state["last_refresh"] = datetime.now()
    ago  = (datetime.now() - st.session_state["last_refresh"]).total_seconds()
    mins = int(ago // 60)
    st.caption(f"🕐 {'Just now' if mins==0 else f'{mins}m ago'}")

    auto = st.toggle("Auto-refresh (5 min)", value=False)
    if auto and ago > 300:
        refresh()
        st.session_state["last_refresh"] = datetime.now()
        st.rerun()

    st.divider()
    st.markdown("<span style='font-size:0.68rem;font-weight:700;letter-spacing:2px;color:#2d3561;text-transform:uppercase'>Navigation</span>", unsafe_allow_html=True)
    page = st.radio("", [
        "⚡  Overview",
        "📊  Skill Analytics",
        "💰  Salary Intelligence",
        "🤖  ML Insights",
        "🎯  Job Matcher",
        "🎓  Career Advisor",
        "🗂️  Data Explorer",
    ], label_visibility="collapsed")

    st.divider()
    st.markdown("<span style='font-size:0.68rem;font-weight:700;letter-spacing:2px;color:#2d3561;text-transform:uppercase'>Filters</span>", unsafe_allow_html=True)

# ── Load & filter ─────────────────────────────────────────────────────────────
df = get_data()
if df.empty:
    st.markdown("""
    <div class="page-header" style="text-align:center;padding:60px">
        <div style="font-size:3rem;margin-bottom:16px">⚡</div>
        <h2 style="color:#a78bfa;margin:0 0 12px">No data yet</h2>
        <p style="color:#4a5280">Click <b>Fetch Live Data</b> in the sidebar to pull real job postings.<br>
        If Supabase is paused, restore it first at supabase.com/dashboard</p>
    </div>""", unsafe_allow_html=True)
    st.stop()

locs       = sorted(df["location"].dropna().unique())
srcs       = sorted(df["source"].dropna().unique())
india_only = st.sidebar.toggle("🇮🇳 India only", value=False)
sel_locs   = st.sidebar.multiselect("Location", locs, default=locs)
sel_srcs   = st.sidebar.multiselect("Source",   srcs, default=srcs)

fdf = df.copy()
if india_only: fdf = fdf[fdf["location"].fillna("").str.contains("india", case=False)]
if sel_locs:   fdf = fdf[fdf["location"].isin(sel_locs)]
if sel_srcs:   fdf = fdf[fdf["source"].isin(sel_srcs)]

all_skills = set(sk for s in fdf["skills"].dropna() for sk in s)
if fdf.empty:
    st.warning("No data matches current filters.")
    st.stop()

# ════════════════════════════════════════════════════════════════════════════
# ⚡ OVERVIEW
# ════════════════════════════════════════════════════════════════════════════
if page == "⚡  Overview":
    page_header("LIVE MARKET INTELLIGENCE","Real-Time Job Market Pulse",
                "Live intelligence on hiring trends, in-demand skills, salary benchmarks, "
                "and AI-powered career insights — updated directly from real job postings.")

    kpi_row([
        ("📄", len(fdf),                   "Job Postings",    "purple"),
        ("🏢", fdf["company"].nunique(),    "Companies",       "blue"),
        ("📍", fdf["location"].nunique(),   "Locations",       "green"),
        ("🛠️", len(all_skills),             "Skills Detected", "amber"),
        ("🌐", fdf["source"].nunique(),     "Data Sources",    "rose"),
    ])

    c1, c2 = st.columns([3, 2], gap="large")
    with c1:
        section("🔥","Most In-Demand Skills")
        top10 = top_skills(fdf, top_n=12)
        fig = go.Figure(go.Bar(
            x=top10["count"], y=top10["skill"], orientation="h",
            marker=dict(
                color=top10["count"],
                colorscale=[[0,"#1a0f3d"],[0.4,"#4f1dc8"],[0.7,"#7c3aed"],[1,"#a78bfa"]],
                line=dict(color="rgba(167,139,250,0.15)", width=0.5),
            ),
            text=top10["count"], textposition="outside",
            textfont=dict(color="#6b7a9e", size=11),
        ))
        pt(fig, h=420, title="Top Skills Across All Job Postings",
           yaxis=dict(categoryorder="total ascending",**AXIS),
           xaxis=dict(title="Job Postings",**AXIS))
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        section("📍","Jobs by Location")
        lc = fdf["location"].value_counts().reset_index()
        lc.columns = ["location","count"]
        fig2 = go.Figure(go.Pie(
            labels=lc["location"], values=lc["count"], hole=0.62,
            marker=dict(colors=COLORS, line=dict(color="#06060f", width=2)),
            textinfo="percent", textfont=dict(size=11, color="#e2e8f0"),
        ))
        fig2.add_annotation(text=f"<b>{len(fdf)}</b><br><span style='font-size:10px'>jobs</span>",
                            x=0.5, y=0.5, showarrow=False,
                            font=dict(size=16, color="#a78bfa"), align="center")
        pt(fig2, h=300, title="Distribution by Location", showlegend=True,
           legend=dict(orientation="v", x=1, y=0.5, font=dict(size=11)))
        st.plotly_chart(fig2, use_container_width=True)

        section("🌐","Sources")
        src_c = fdf["source"].value_counts().reset_index()
        src_c.columns = ["source","count"]
        fig3 = px.bar(src_c, x="source", y="count", color="count",
                      color_continuous_scale=[[0,"#1a1040"],[1,"#7c3aed"]])
        fig3.update_layout(coloraxis_showscale=False)
        pt(fig3, h=130, xaxis=dict(title="",**AXIS), yaxis=dict(title="",**AXIS))
        st.plotly_chart(fig3, use_container_width=True)

    section("☁️","Skill Word Cloud")
    top30 = top_skills(fdf, top_n=30)
    if not top30.empty:
        freq = dict(zip(top30["skill"], top30["count"]))
        wc   = WordCloud(width=1400, height=300, background_color="#06060f",
                         colormap="cool", max_font_size=80, min_font_size=12,
                         prefer_horizontal=0.8).generate_from_frequencies(freq)
        fig_wc, ax = plt.subplots(figsize=(14,3))
        fig_wc.patch.set_facecolor("#06060f"); ax.set_facecolor("#06060f")
        ax.imshow(wc, interpolation="bilinear"); ax.axis("off")
        st.pyplot(fig_wc)

    section("📋","Latest Postings")
    recent = fdf[["title","company","location","salary","source"]].head(8)
    st.dataframe(recent, use_container_width=True, hide_index=True)

# ════════════════════════════════════════════════════════════════════════════
# 📊 SKILL ANALYTICS
# ════════════════════════════════════════════════════════════════════════════
elif page == "📊  Skill Analytics":
    page_header("DEEP DIVE ANALYTICS","Skill Market Analysis",
                "Comprehensive breakdown of skill demand — what technologies employers want most, "
                "where demand is highest, and which skills cluster together.")

    tab1, tab2, tab3 = st.tabs(["🏆  Top Skills","🌍  By Location","🔗  Co-occurrence"])

    with tab1:
        top_n = st.slider("Number of skills to display", 5, 30, 20)
        sk    = top_skills(fdf, top_n=top_n)

        if sk.empty:
            st.info("Not enough data — run the pipeline to fetch live postings.")
        else:
            top1    = sk.iloc[0]
            top_cat = sk.groupby("category")["count"].sum().idxmax()
            st.markdown(f"""
            <div style="background:linear-gradient(120deg,rgba(124,58,237,0.1),rgba(37,99,235,0.08));
                        border:1px solid rgba(124,58,237,0.25);border-radius:12px;
                        padding:16px 22px;margin-bottom:20px;display:flex;gap:40px;flex-wrap:wrap">
                <div>
                    <div style="font-size:0.68rem;font-weight:700;letter-spacing:2px;color:#7c3aed;
                                text-transform:uppercase;margin-bottom:4px">#1 Most Demanded Skill</div>
                    <div style="font-size:1.4rem;font-weight:800;color:#f1f5f9">{top1['skill'].title()}</div>
                    <div style="font-size:0.82rem;color:#6b7a9e">Appears in <b style="color:#a78bfa">{top1['count']}</b> job postings</div>
                </div>
                <div style="border-left:1px solid rgba(120,80,255,0.2);padding-left:40px">
                    <div style="font-size:0.68rem;font-weight:700;letter-spacing:2px;color:#2563eb;
                                text-transform:uppercase;margin-bottom:4px">Hottest Category</div>
                    <div style="font-size:1.4rem;font-weight:800;color:#f1f5f9">{top_cat}</div>
                    <div style="font-size:0.82rem;color:#6b7a9e"><b style="color:#60a5fa">{sk[sk['category']==top_cat]['count'].sum()}</b> total postings</div>
                </div>
                <div style="border-left:1px solid rgba(120,80,255,0.2);padding-left:40px">
                    <div style="font-size:0.68rem;font-weight:700;letter-spacing:2px;color:#10b981;
                                text-transform:uppercase;margin-bottom:4px">Skills Analyzed</div>
                    <div style="font-size:1.4rem;font-weight:800;color:#f1f5f9">{len(sk)}</div>
                    <div style="font-size:0.82rem;color:#6b7a9e">across <b style="color:#34d399">{sk['category'].nunique()}</b> categories</div>
                </div>
            </div>""", unsafe_allow_html=True)

            c1, c2 = st.columns([3,2], gap="large")
            with c1:
                sk2        = sk.copy()
                sk2["pct"] = (sk2["count"] / len(fdf) * 100).round(1)
                fig = go.Figure(go.Bar(
                    x=sk2["count"], y=sk2["skill"], orientation="h",
                    marker=dict(
                        color=sk2["count"],
                        colorscale=[[0,"#1a0f3d"],[0.4,"#4f1dc8"],[0.7,"#7c3aed"],[1,"#a78bfa"]],
                        line=dict(color="rgba(167,139,250,0.15)", width=0.5),
                    ),
                    text=[f"{c}  ({p}%)" for c,p in zip(sk2["count"], sk2["pct"])],
                    textposition="outside",
                    textfont=dict(color="#6b7a9e", size=10),
                    customdata=sk2[["category","pct"]].values,
                    hovertemplate="<b>%{y}</b><br>Postings: %{x}<br>% of all jobs: %{customdata[1]}%<br>Category: %{customdata[0]}<extra></extra>",
                ))
                pt(fig, h=560, title="Skill Demand — Count & % of All Job Postings",
                   yaxis=dict(categoryorder="total ascending",**AXIS),
                   xaxis=dict(title="Number of Job Postings",**AXIS))
                st.plotly_chart(fig, use_container_width=True)

            with c2:
                cat_c = sk.groupby("category")["count"].sum().reset_index().sort_values("count", ascending=False)
                fig2 = go.Figure(go.Pie(
                    labels=cat_c["category"], values=cat_c["count"], hole=0.58,
                    marker=dict(colors=COLORS, line=dict(color="#06060f", width=2)),
                    textinfo="percent", textfont=dict(size=11, color="#e2e8f0"),
                    hovertemplate="<b>%{label}</b><br>Postings: %{value}<br>Share: %{percent}<extra></extra>",
                ))
                fig2.add_annotation(text=f"<b>{len(sk)}</b><br><span style='font-size:10px'>skills</span>",
                                    x=0.5, y=0.5, showarrow=False,
                                    font=dict(size=15, color="#a78bfa"), align="center")
                pt(fig2, h=280, title="Share by Skill Category", showlegend=True,
                   legend=dict(orientation="v", x=1.02, y=0.5, font=dict(size=10, color="#6b7a9e")))
                st.plotly_chart(fig2, use_container_width=True)

                top_per_cat = (sk.sort_values("count", ascending=False)
                                 .groupby("category").first().reset_index()
                                 [["category","skill","count"]])
                top_per_cat.columns = ["Category","Top Skill","Postings"]
                st.caption("**Top skill per category:**")
                st.dataframe(top_per_cat, use_container_width=True, hide_index=True, height=220)

            section("🗂️","Skill Hierarchy — Category → Skill")
            fig3 = px.treemap(sk, path=["category","skill"], values="count",
                              color="count",
                              color_continuous_scale=[[0,"#0d0620"],[0.4,"#2d1b8a"],[0.7,"#5b21b6"],[1,"#a78bfa"]])
            fig3.update_traces(textinfo="label+value", textfont=dict(size=12, color="#f1f5f9"))
            pt(fig3, h=420, title="Treemap: Skill Demand by Category")
            st.plotly_chart(fig3, use_container_width=True)
            st.caption("Box size = number of job postings. Darker = higher demand.")

    with tab2:
        dl = skill_demand_by_group(fdf, group_col="location", top_n_skills=12)
        if not dl.empty:
            section("🌡️","Skill Demand Heatmap")
            pivot = dl.pivot_table(index="skill", columns="location", values="count", fill_value=0)
            fig = px.imshow(pivot,
                            color_continuous_scale=[[0,"#06060f"],[0.3,"#1a1040"],[0.6,"#4f1dc8"],[1,"#a78bfa"]],
                            aspect="auto", text_auto=True)
            fig.update_traces(textfont=dict(size=10, color="#e2e8f0"))
            pt(fig, h=480, title="Skill × Location Matrix (darker = more demand)")
            st.plotly_chart(fig, use_container_width=True)
            st.caption("Each cell = number of job postings in that location mentioning that skill.")

            section("📊","Side-by-Side Comparison")
            fig2 = px.bar(dl, x="skill", y="count", color="location",
                          barmode="group", color_discrete_sequence=COLORS)
            pt(fig2, h=400, title="Skill Demand Grouped by Location",
               xaxis=dict(tickangle=-35, title="Skill",**AXIS),
               yaxis=dict(title="Job Postings",**AXIS))
            st.plotly_chart(fig2, use_container_width=True)
        else:
            st.info("Not enough location variety in current data.")

    with tab3:
        section("🔗","Skill Co-occurrence — Skills That Appear Together")
        st.caption("High co-occurrence = employers expect both skills. Learn these pairs together.")
        cooc = skill_cooccurrence_matrix(fdf, top_n=15)
        if not cooc.empty:
            fig = px.imshow(cooc,
                            color_continuous_scale=[[0,"#06060f"],[0.4,"#1a1040"],[0.7,"#4f1dc8"],[1,"#a78bfa"]],
                            aspect="auto", text_auto=True)
            fig.update_traces(textfont=dict(size=9, color="#e2e8f0"))
            pt(fig, h=560, title="Skill Co-occurrence Matrix — Darker = More Frequently Paired")
            st.plotly_chart(fig, use_container_width=True)

            pairs = []
            for i in range(len(cooc.index)):
                for j in range(i+1, len(cooc.columns)):
                    val = cooc.iloc[i,j]
                    if val > 0:
                        pairs.append((cooc.index[i], cooc.columns[j], int(val)))
            if pairs:
                pairs_df = (pd.DataFrame(pairs, columns=["Skill A","Skill B","Co-occurrences"])
                             .sort_values("Co-occurrences", ascending=False).head(10))
                section("⚡","Top 10 Most Frequently Paired Skills")
                st.dataframe(pairs_df, use_container_width=True, hide_index=True)
        else:
            st.info("Not enough skill data.")

# ════════════════════════════════════════════════════════════════════════════
# 💰 SALARY INTELLIGENCE
# ════════════════════════════════════════════════════════════════════════════
elif page == "💰  Salary Intelligence":
    page_header("COMPENSATION ANALYTICS","Salary Intelligence",
                "Market salary benchmarks, distributions, and AI-powered salary predictor "
                "trained on real job postings.")

    sal_df = salary_distribution(fdf)
    if not sal_df.empty:
        kpi_row([
            ("📊", f"₹{sal_df['salary_avg'].mean():,.0f}",  "Average Salary",   "purple"),
            ("📈", f"₹{sal_df['salary_avg'].median():,.0f}","Median Salary",    "blue"),
            ("🏆", f"₹{sal_df['salary_avg'].max():,.0f}",   "Highest Salary",   "green"),
            ("💡", f"₹{sal_df['salary_avg'].min():,.0f}",   "Entry Level",      "amber"),
            ("📋", str(len(sal_df)),                         "With Salary Data", "rose"),
        ])
        c1, c2 = st.columns(2, gap="large")
        with c1:
            fig = go.Figure(go.Histogram(
                x=sal_df["salary_avg"], nbinsx=14,
                marker=dict(color="rgba(124,58,237,0.7)",
                            line=dict(color="rgba(167,139,250,0.5)", width=1)),
            ))
            pt(fig, h=340, title="Salary Distribution",
               xaxis=dict(title="Salary (₹)",**AXIS), yaxis=dict(title="Count",**AXIS))
            st.plotly_chart(fig, use_container_width=True)
        with c2:
            fig2 = go.Figure()
            for i,(loc,grp) in enumerate(sal_df.groupby("location")):
                fig2.add_trace(go.Box(y=grp["salary_avg"], name=loc,
                                      marker_color=COLORS[i%len(COLORS)],
                                      line_color=COLORS[i%len(COLORS)]))
            pt(fig2, h=340, title="Salary Range by Location",
               xaxis=dict(tickangle=-30,**AXIS), yaxis=dict(title="Salary (₹)",**AXIS),
               showlegend=False)
            st.plotly_chart(fig2, use_container_width=True)

        if "skill_count" not in sal_df.columns:
            sal_df["skill_count"] = sal_df["skills"].apply(lambda s: len(s) if isinstance(s,list) else 0)
        fig3 = px.scatter(sal_df, x="skill_count", y="salary_avg",
                          color="location", size="salary_avg",
                          hover_data=["title","company"],
                          title="Salary vs. Number of Skills Required",
                          color_discrete_sequence=COLORS)
        pt(fig3, h=400, xaxis=dict(title="Skills Required",**AXIS), yaxis=dict(title="Avg Salary (₹)",**AXIS))
        st.plotly_chart(fig3, use_container_width=True)
    else:
        st.info("Not enough salary data. Run pipeline with live data.")

    st.divider()
    st.markdown("""
    <div class="page-header" style="padding:28px 36px">
        <div class="ph-eyebrow">AI-POWERED PREDICTION</div>
        <h2 class="ph-title" style="font-size:1.8rem">Salary Predictor</h2>
        <p class="ph-desc">Stacking Ensemble (Gradient Boosting + Random Forest + Ridge) trained on live market data.</p>
    </div>""", unsafe_allow_html=True)

    with st.form("salary_form"):
        c1, c2 = st.columns(2)
        pred_title    = c1.text_input("💼 Job Title",   value="Senior Data Scientist")
        pred_location = c2.text_input("📍 Location",    value="Bangalore")
        pred_skills   = st.text_input("🛠️ Your Skills (comma-separated)",
                                       value="python, machine learning, aws, sql, tensorflow, docker")
        exp_level = st.select_slider("📅 Seniority Level",
                                      ["Intern","Junior","Mid-Level","Senior","Lead","Principal","Director"],
                                      value="Senior")
        go_pred = st.form_submit_button("🔮 Predict Salary", use_container_width=True)

    if go_pred:
        skills_list = [s.strip().lower() for s in pred_skills.split(",") if s.strip()]
        sp = get_salary_predictor(len(fdf))
        if sp.is_trained:
            r = sp.predict(pred_title, pred_location, skills_list)
            st.markdown(f"""
            <div class="pred-row">
                <div class="pred-card">
                    <div class="pred-label">Minimum</div>
                    <div class="pred-value">₹{r['predicted_min']:,.0f}</div>
                </div>
                <div class="pred-card" style="border-color:rgba(124,58,237,0.4);background:linear-gradient(145deg,#130d2e,#1a1040)">
                    <div class="pred-label">Expected</div>
                    <div class="pred-value pred-value-main">₹{r['predicted_avg']:,.0f}</div>
                    <div class="pred-conf">Confidence: {r['confidence']}</div>
                </div>
                <div class="pred-card">
                    <div class="pred-label">Maximum</div>
                    <div class="pred-value">₹{r['predicted_max']:,.0f}</div>
                </div>
                <div class="pred-card">
                    <div class="pred-label">Model R²</div>
                    <div class="pred-value">{r.get('model_r2',0):.3f}</div>
                    <div class="pred-conf">{r.get('algorithm','Ensemble')[:22]}</div>
                </div>
            </div>""", unsafe_allow_html=True)

            fig_r = go.Figure(go.Bar(
                x=["Minimum","Expected","Maximum"],
                y=[r["predicted_min"],r["predicted_avg"],r["predicted_max"]],
                marker=dict(color=["rgba(124,58,237,0.6)","rgba(124,58,237,1)","rgba(124,58,237,0.6)"],
                            line=dict(color="rgba(167,139,250,0.4)", width=1)),
                text=[f"₹{v:,.0f}" for v in [r["predicted_min"],r["predicted_avg"],r["predicted_max"]]],
                textposition="outside", textfont=dict(color="#c4cce0"),
            ))
            pt(fig_r, h=300, title=f"Predicted Salary Range — {pred_title}",
               yaxis=dict(title="Salary (₹)",**AXIS), showlegend=False)
            st.plotly_chart(fig_r, use_container_width=True)

            imp = sp.feature_importance()
            if not imp.empty:
                with st.expander("📊 Feature Importance — What drives this prediction"):
                    fig_i = px.bar(imp.head(10), x="importance", y="feature", orientation="h",
                                   color="importance",
                                   color_continuous_scale=[[0,"#1a1040"],[1,"#a78bfa"]])
                    fig_i.update_layout(coloraxis_showscale=False)
                    pt(fig_i, h=320, yaxis=dict(categoryorder="total ascending",**AXIS))
                    st.plotly_chart(fig_i, use_container_width=True)
        else:
            st.warning("⚠️ Not enough salary data to train the model. Run the live pipeline.")

# ════════════════════════════════════════════════════════════════════════════
# 🤖 ML INSIGHTS
# ════════════════════════════════════════════════════════════════════════════
elif page == "🤖  ML Insights":
    page_header("MACHINE LEARNING","ML-Powered Insights",
                "Unsupervised job clustering with KMeans + TF-IDF, and skill demand forecasting "
                "using Polynomial Regression with 95% confidence intervals.")

    tab1, tab2 = st.tabs(["📦  Job Clustering (KMeans)","📈  Skill Trend Forecast"])

    with tab1:
        n_cl = st.slider("Number of clusters", 2, 8, 4)
        clustered, labels = cluster_job_categories(fdf, n_clusters=n_cl)
        counts  = clustered["cluster"].value_counts().sort_index()
        summary = pd.DataFrame({
            "Cluster":    [f"Cluster {i}" for i in counts.index],
            "Jobs":       counts.values,
            "Key Terms":  [labels.get(i,"") for i in counts.index],
        })
        c1, c2 = st.columns([1,2], gap="large")
        with c1:
            fig = go.Figure(go.Pie(
                labels=summary["Cluster"], values=summary["Jobs"], hole=0.55,
                marker=dict(colors=COLORS, line=dict(color="#06060f", width=2)),
                textinfo="percent+label",
            ))
            pt(fig, h=360, title="Cluster Distribution", showlegend=False)
            st.plotly_chart(fig, use_container_width=True)
        with c2:
            fig2 = px.bar(summary, x="Cluster", y="Jobs", text="Jobs", color="Jobs",
                          color_continuous_scale=[[0,"#1a1040"],[0.5,"#4f1dc8"],[1,"#a78bfa"]])
            fig2.update_layout(coloraxis_showscale=False)
            pt(fig2, h=180, yaxis=dict(title="",**AXIS))
            st.plotly_chart(fig2, use_container_width=True)
            st.dataframe(summary, use_container_width=True, hide_index=True, height=160)

        for i in sorted(clustered["cluster"].unique()):
            cj = clustered[clustered["cluster"]==i][["title","company","location"]]
            with st.expander(f"📂 Cluster {i} — {labels.get(i,'')}  ({len(cj)} jobs)"):
                st.dataframe(cj, use_container_width=True, hide_index=True)

    with tab2:
        gdf = estimate_skill_growth(fdf, top_n=15)

        if gdf.empty or "growth_pct" not in gdf.columns or len(gdf) == 0:
            st.info("⚠️ Not enough skill data to generate forecast. "
                    "Run the pipeline to fetch more live job postings.")
        else:
            surging   = gdf[gdf["trend"].str.contains("Surging",  na=False)]
            rising    = gdf[gdf["trend"].str.contains("Rising",   na=False)]
            declining = gdf[gdf["trend"].str.contains("Declining",na=False)]

            st.markdown(f"""
            <div style="display:flex;gap:16px;margin-bottom:20px;flex-wrap:wrap">
                <div style="flex:1;min-width:140px;background:rgba(16,185,129,0.08);border:1px solid rgba(16,185,129,0.25);
                            border-radius:12px;padding:16px;text-align:center">
                    <div style="font-size:1.8rem;font-weight:800;color:#10b981">{len(surging)}</div>
                    <div style="font-size:0.72rem;color:#6b7a9e;text-transform:uppercase;letter-spacing:1px">🚀 Surging</div>
                </div>
                <div style="flex:1;min-width:140px;background:rgba(37,99,235,0.08);border:1px solid rgba(37,99,235,0.25);
                            border-radius:12px;padding:16px;text-align:center">
                    <div style="font-size:1.8rem;font-weight:800;color:#60a5fa">{len(rising)}</div>
                    <div style="font-size:0.72rem;color:#6b7a9e;text-transform:uppercase;letter-spacing:1px">📈 Rising</div>
                </div>
                <div style="flex:1;min-width:140px;background:rgba(244,63,94,0.08);border:1px solid rgba(244,63,94,0.25);
                            border-radius:12px;padding:16px;text-align:center">
                    <div style="font-size:1.8rem;font-weight:800;color:#f43f5e">{len(declining)}</div>
                    <div style="font-size:0.72rem;color:#6b7a9e;text-transform:uppercase;letter-spacing:1px">📉 Declining</div>
                </div>
            </div>""", unsafe_allow_html=True)

            c1, c2 = st.columns(2, gap="large")
            with c1:
                section("📊","12-Month Growth Rate by Skill")
                fig = px.bar(
                    gdf.head(12), x="skill", y="growth_pct",
                    color="growth_pct",
                    color_continuous_scale=[[0,"#f43f5e"],[0.35,"#f59e0b"],[0.6,"#3b82f6"],[1,"#10b981"]],
                    text=gdf.head(12)["growth_pct"].apply(lambda x: f"{x:+.1f}%"),
                    custom_data=gdf.head(12)[["current_demand","trend","salary_premium"]].values,
                )
                fig.update_traces(
                    textposition="outside", textfont=dict(size=10, color="#94a3b8"),
                    hovertemplate="<b>%{x}</b><br>Growth: %{y:+.1f}%<br>Current: %{customdata[0]} jobs<br>Trend: %{customdata[1]}<extra></extra>",
                )
                fig.add_hline(y=0, line_dash="dot", line_color="rgba(120,80,255,0.3)", line_width=1.5)
                fig.update_layout(coloraxis_showscale=False)
                pt(fig, h=420, xaxis=dict(tickangle=-35, title="Skill",**AXIS),
                   yaxis=dict(title="Predicted Growth (%)",**AXIS))
                st.plotly_chart(fig, use_container_width=True)
                st.caption("Green = growing demand · Red = declining · % = predicted 12-month change")

            with c2:
                section("📈","Demand Forecast Timeline")
                fig2 = go.Figure()
                line_colors = ["#7c3aed","#2563eb","#10b981","#f59e0b","#f43f5e","#8b5cf6"]
                for idx,(_, row) in enumerate(gdf.head(6).iterrows()):
                    col = line_colors[idx % len(line_colors)]
                    fig2.add_trace(go.Scatter(
                        x=["Now","3 Months","6 Months","12 Months"],
                        y=[row["current_demand"],row["predicted_3m"],row["predicted_6m"],row["predicted_12m"]],
                        name=row["skill"], mode="lines+markers",
                        line=dict(width=2.5, color=col),
                        marker=dict(size=7, color=col, line=dict(color="#06060f", width=1.5)),
                        hovertemplate=f"<b>{row['skill']}</b><br>%{{x}}: %{{y:.0f}} jobs<extra></extra>",
                    ))
                pt(fig2, h=420, title="Top 6 Skills — 12-Month Forecast",
                   yaxis=dict(title="Predicted Job Postings",**AXIS),
                   xaxis=dict(title="Time Period",**AXIS))
                st.plotly_chart(fig2, use_container_width=True)
                st.caption("Lines show predicted demand over 12 months based on current trends")

            section("💡","Skill Opportunity Map — Best Skills to Learn")
            st.caption("Top-right = high demand AND high growth = best investment. Bubble size = salary premium.")
            bubble = gdf.copy()
            bubble["abs_sal"] = bubble["salary_premium"].abs() + 1
            fig3 = px.scatter(bubble, x="current_demand", y="growth_pct",
                              size="abs_sal", color="trend", text="skill",
                              color_discrete_map={
                                  "🚀 Surging":"#10b981","📈 Rising":"#60a5fa",
                                  "➡️ Stable":"#94a3b8","📉 Declining":"#f43f5e",
                              },
                              hover_data={"current_demand":True,"growth_pct":True,"salary_premium":True},
                              size_max=40)
            fig3.update_traces(textposition="top center", textfont=dict(size=10, color="#c4cce0"))
            fig3.add_hline(y=0, line_dash="dot", line_color="rgba(120,80,255,0.3)", line_width=1)
            fig3.add_vline(x=gdf["current_demand"].median(), line_dash="dot",
                           line_color="rgba(120,80,255,0.3)", line_width=1)
            fig3.add_annotation(x=gdf["current_demand"].max()*0.8, y=gdf["growth_pct"].max()*0.85,
                                text="🎯 Learn these", showarrow=False,
                                font=dict(color="#10b981", size=12))
            pt(fig3, h=480, xaxis=dict(title="Current Demand (Job Postings)",**AXIS),
               yaxis=dict(title="Predicted 12M Growth (%)",**AXIS))
            st.plotly_chart(fig3, use_container_width=True)

            section("📋","Full Forecast Data Table")
            disp = gdf[["skill","current_demand","growth_pct","predicted_3m","predicted_6m",
                         "predicted_12m","salary_premium","diversity_score","trend"]].copy()
            disp.columns = ["Skill","Now","Growth %","3M","6M","12M","Salary Premium %","Diversity","Trend"]
            st.dataframe(disp, use_container_width=True, hide_index=True, height=380)
            st.caption("Growth % = predicted change over 12 months · Salary Premium % = pay uplift vs average · "
                       "Diversity = how often this skill appears alongside varied other skills")

# ════════════════════════════════════════════════════════════════════════════
# 🎯 JOB MATCHER
# ════════════════════════════════════════════════════════════════════════════
elif page == "🎯  Job Matcher":
    page_header("AI-POWERED MATCHING","Job Matcher",
                "BM25 + TF-IDF Cosine Similarity + Jaccard Skill Overlap + Seniority Alignment "
                "combined via Weighted Rank Fusion.")

    with st.form("match_form"):
        c1, c2 = st.columns(2)
        match_skills = c1.text_input("🛠️ Your Skills",
                                      value="python, sql, machine learning, pandas, aws",
                                      placeholder="python, sql, machine learning, aws...")
        match_title  = c2.text_input("💼 Target Role", value="Data Scientist")
        c3, c4 = st.columns(2)
        exp_level = c3.selectbox("📅 Experience Level",
                                  ["Intern","Junior","Mid-Level","Senior","Lead","Principal"], index=3)
        top_n_m = c4.slider("Results to show", 3, 10, 5)
        go_match = st.form_submit_button("🎯 Find My Best Matches", use_container_width=True)

    if go_match:
        skills_list = [s.strip().lower() for s in match_skills.split(",") if s.strip()]
        exp_map     = {"Intern":0,"Junior":1,"Mid-Level":2,"Senior":3,"Lead":4,"Principal":5}
        exp_int     = exp_map.get(exp_level, 2)
        matcher     = get_matcher(len(fdf))

        if matcher:
            section("🌐","Your Skills vs. The Entire Market")
            market_top  = top_skills(fdf, top_n=25)
            user_set    = set(skills_list)
            mkt_have    = market_top[market_top["skill"].isin(user_set)]
            mkt_missing = market_top[~market_top["skill"].isin(user_set)]
            cov         = round(len(mkt_have)/max(len(market_top),1)*100)

            kpi_row([
                ("✅", len(mkt_have),    "Skills You Have",       "green"),
                ("⚡", len(mkt_missing), "Market Skills Missing", "amber"),
                ("🎯", f"{cov}%",        "Market Coverage",       "purple"),
                ("","","","blue"), ("","","","rose"),
            ])

            if not mkt_missing.empty:
                chips = " ".join(
                    f'<span class="chip chip-gap">+{r["skill"]}</span>'
                    for _,r in mkt_missing.head(12).iterrows()
                )
                st.markdown(f"**Top market skills to add:**<br>{chips}", unsafe_allow_html=True)

            st.divider()
            matches = matcher.match(skills_list, match_title, exp_int, top_n=top_n_m)
            matches = matches.drop_duplicates(subset=["title","company"]).reset_index(drop=True)

            section("🎯",f"Top {len(matches)} Job Matches")
            for i,row in matches.iterrows():
                score   = row["match_score"]
                missing = row.get("missing_skills",[]) or []
                sc_cls  = "match-score-high" if score>=60 else "match-score-medium" if score>=35 else "match-score-low"

                with st.container(border=True):
                    cc1, cc2 = st.columns([5,1])
                    with cc1:
                        st.markdown(f"**#{i+1} — {row['title']}**")
                        meta = f"🏢 {row.get('company','N/A')}  ·  📍 {row.get('location','N/A')}"
                        if row.get("salary"): meta += f"  ·  💰 {row['salary']}"
                        st.caption(meta)
                        if missing:
                            chips = " ".join(f'<span class="chip chip-gap">+{s}</span>' for s in missing[:6])
                            st.markdown(f"Skills to add: {chips}", unsafe_allow_html=True)
                        else:
                            st.markdown('<span class="chip chip-have">✅ All skills covered</span>', unsafe_allow_html=True)
                    with cc2:
                        st.markdown(f'<div class="{sc_cls}">{score:.0f}%</div>', unsafe_allow_html=True)
                        st.caption(f"Skill: {row.get('skill_overlap',0):.0f}%")

            if not matches.empty:
                best = matches.iloc[0]
                fig  = go.Figure(go.Scatterpolar(
                    r=[best["match_score"],best.get("skill_overlap",0),
                       best.get("seniority_fit",70),65,75],
                    theta=["Overall Match","Skill Overlap","Seniority Fit","Text Similarity","Role Relevance"],
                    fill="toself",
                    fillcolor="rgba(124,58,237,0.12)",
                    line=dict(color="#7c3aed", width=2),
                    marker=dict(color="#a78bfa", size=7),
                ))
                fig.update_layout(**PT,
                    polar=dict(
                        bgcolor="rgba(13,15,34,0.8)",
                        radialaxis=dict(visible=True, range=[0,100],
                                        gridcolor="rgba(120,80,255,0.1)",
                                        tickfont=dict(color=TEXT)),
                        angularaxis=dict(gridcolor="rgba(120,80,255,0.1)",
                                         tickfont=dict(color=TEXT)),
                    ),
                    title=dict(text=f"Match Radar — {best['title']}",
                               font=dict(color="#c4cce0", size=14)),
                    height=420, margin=dict(l=60,r=60,t=60,b=60)
                )
                st.plotly_chart(fig, use_container_width=True)

# ════════════════════════════════════════════════════════════════════════════
# 🎓 CAREER ADVISOR
# ════════════════════════════════════════════════════════════════════════════
elif page == "🎓  Career Advisor":
    page_header("PERSONALIZED INTELLIGENCE","Career Advisor",
                "Skill gap analysis against live market demand, market coverage gauge, "
                "and a personalized learning path with curated course recommendations.")

    user_input  = st.text_input("🛠️ Enter your current skills (comma-separated)",
                                 value="python, excel, sql",
                                 placeholder="python, sql, machine learning, tableau...")
    user_skills = [s.strip().lower() for s in user_input.split(",") if s.strip()]

    if st.button("🚀 Analyze My Profile & Generate Learning Path", use_container_width=True):
        top20    = top_skills(fdf, top_n=20)
        market   = set(top20["skill"])
        have     = set(user_skills)
        have_top = have & market
        gap      = market - have
        cov      = round(len(have_top)/max(len(market),1)*100)

        kpi_row([
            ("✅", len(have_top),          "Market-Ready Skills",  "green"),
            ("⚡", len(gap),               "Skills to Learn",      "amber"),
            ("🎯", f"{cov}%",             "Market Coverage",      "purple"),
            ("📚", str(len(user_skills)), "Your Total Skills",    "blue"),
            ("🏆", str(len(market)),      "Top Market Skills",    "rose"),
        ])

        fig_g = go.Figure(go.Indicator(
            mode="gauge+number",
            value=cov,
            title=dict(text="Market Skill Coverage", font=dict(color="#c4cce0", size=13)),
            number=dict(suffix="%", font=dict(color="#a78bfa", size=40,
                                               family="JetBrains Mono")),
            gauge=dict(
                axis=dict(range=[0,100], tickcolor=TEXT, tickfont=dict(color=TEXT), nticks=6),
                bar=dict(color="#7c3aed", thickness=0.28),
                bgcolor="rgba(13,15,34,0)",
                bordercolor="rgba(120,80,255,0.2)",
                steps=[
                    dict(range=[0,40],  color="rgba(244,63,94,0.08)"),
                    dict(range=[40,70], color="rgba(245,158,11,0.08)"),
                    dict(range=[70,100],color="rgba(16,185,129,0.08)"),
                ],
                threshold=dict(line=dict(color="#10b981", width=3), thickness=0.8, value=70),
            ),
        ))
        fig_g.update_layout(**PT, height=260)
        st.plotly_chart(fig_g, use_container_width=True)

        c1, c2 = st.columns(2, gap="large")
        with c1:
            section("✅","Skills You Have (in Top 20)")
            hdf = top20[top20["skill"].isin(have_top)]
            if not hdf.empty:
                fig = px.bar(hdf, x="count", y="skill", orientation="h",
                             color="count",
                             color_continuous_scale=[[0,"#0d2a1e"],[1,"#10b981"]])
                fig.update_layout(coloraxis_showscale=False)
                pt(fig, h=300, xaxis=dict(title="Postings",**AXIS),
                   yaxis=dict(categoryorder="total ascending",**AXIS))
                st.plotly_chart(fig, use_container_width=True)
        with c2:
            section("⚡","Top Skills to Learn")
            gdf2 = top20[top20["skill"].isin(gap)]
            if not gdf2.empty:
                fig2 = px.bar(gdf2, x="count", y="skill", orientation="h",
                              color="count",
                              color_continuous_scale=[[0,"#2a1a0a"],[1,"#f59e0b"]])
                fig2.update_layout(coloraxis_showscale=False)
                pt(fig2, h=300, xaxis=dict(title="Postings",**AXIS),
                   yaxis=dict(categoryorder="total ascending",**AXIS))
                st.plotly_chart(fig2, use_container_width=True)

        st.divider()
        section("📚","Your Personalized Learning Path")
        recs = recommend_courses(fdf, user_skills=user_skills)
        if recs.empty:
            st.success("🎉 You already cover all top in-demand market skills!")
        else:
            for i,row in recs.iterrows():
                priority = "🥇" if i<3 else "📘"
                pct = min(row["demand_count"]/15, 1.0)
                with st.expander(f"{priority} **{row['skill'].title()}** — "
                                  f"{row['demand_count']} jobs demand this · `{row['category']}`"):
                    c1, c2 = st.columns([2,1])
                    c1.markdown("**Recommended Course:**")
                    c1.markdown(f"🔗 [{row['recommended_course']}]({row['course_url']})")
                    c2.metric("Market Demand", f"{row['demand_count']} jobs")
                    st.progress(pct, text=f"Demand level: {int(pct*100)}%")

# ════════════════════════════════════════════════════════════════════════════
# 🗂️ DATA EXPLORER
# ════════════════════════════════════════════════════════════════════════════
elif page == "🗂️  Data Explorer":
    page_header("RAW DATA","Data Explorer",
                "Browse, search, and export all live job postings stored in Supabase.")

    c1, c2, c3 = st.columns(3)
    search = c1.text_input("🔍 Search", placeholder="title, company, skill...")
    f_loc  = c2.selectbox("📍 Location", ["All"] + sorted(fdf["location"].dropna().unique()))
    f_src  = c3.selectbox("🌐 Source",   ["All"] + sorted(fdf["source"].dropna().unique()))

    disp = fdf.copy()
    if search:
        mask = (disp["title"].fillna("").str.contains(search, case=False) |
                disp["company"].fillna("").str.contains(search, case=False) |
                disp["location"].fillna("").str.contains(search, case=False))
        disp = disp[mask]
    if f_loc != "All": disp = disp[disp["location"]==f_loc]
    if f_src != "All": disp = disp[disp["source"]==f_src]

    kpi_row([
        ("🔍", len(disp),                  "Results",   "purple"),
        ("🏢", disp["company"].nunique(),   "Companies", "blue"),
        ("📍", disp["location"].nunique(),  "Locations", "green"),
        ("","","","amber"), ("","","","rose"),
    ])

    cols  = ["title","company","location","salary","source","posted_date"]
    avail = [c for c in cols if c in disp.columns]
    st.dataframe(disp[avail], use_container_width=True, hide_index=True, height=500)

    csv = disp.copy()
    if "skills" in csv.columns:
        csv["skills"] = csv["skills"].apply(lambda s: ", ".join(s) if isinstance(s,list) else "")
    st.download_button(
        "⬇️  Export to CSV",
        csv[avail+(["skills"] if "skills" in csv.columns else [])].to_csv(index=False),
        file_name=f"jobpulse_{datetime.now().strftime('%Y%m%d')}.csv",
        mime="text/csv",
        use_container_width=True,
    )
