"""Design system for the VISLAM-ArUco dashboard: theme CSS, animated hero, stepper, section headers, result cards,
legend, glossary.  Everything is plain HTML/CSS injected through st.markdown, so no extra packages are needed."""
import math
import streamlit as st
from vislam.replay import COLORS

CSS = """<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800;900&family=JetBrains+Mono:wght@500;700&display=swap');
:root { --ink:#0b1120; --ink2:#1e293b; --mute:#64748b; --line:#e4e9f2; --brand:#4f46e5; --brand2:#2563eb; --cyan:#06b6d4;
        --grad:linear-gradient(120deg,#4f46e5 0%,#2563eb 50%,#06b6d4 100%); --card:#ffffff; --r:18px; }
html, body, [class*="css"], .stMarkdown, button, input, textarea, select { font-family: Inter, system-ui, -apple-system, 'Segoe UI', sans-serif; }
.stApp { background:
   radial-gradient(1200px 500px at 85% -10%, rgba(79,70,229,.10), transparent 60%),
   radial-gradient(900px 500px at -10% 20%, rgba(6,182,212,.08), transparent 60%), #f6f8fc; }
.block-container { padding-top: 1.2rem; max-width: 1320px; }
header[data-testid="stHeader"] { background: transparent; }
footer { visibility: hidden; }
::selection { background: rgba(79,70,229,.18); }

/* ---------- sidebar ---------- */
section[data-testid="stSidebar"] { background: linear-gradient(180deg,#0b1120 0%,#111a33 100%); border-right: 0; }
section[data-testid="stSidebar"] * { color: #cbd5e1; }
section[data-testid="stSidebar"] h1, section[data-testid="stSidebar"] h2, section[data-testid="stSidebar"] h3,
section[data-testid="stSidebar"] strong { color: #f8fafc !important; }
section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p { color: #8b9ab5 !important; }
section[data-testid="stSidebar"] hr { border-color: rgba(148,163,184,.18); }
section[data-testid="stSidebar"] div[role="radiogroup"] label { background: rgba(255,255,255,.04); border: 1px solid rgba(148,163,184,.14);
   border-radius: 12px; padding: 8px 12px; margin-bottom: 6px; width: 100%; transition: all .15s; }
section[data-testid="stSidebar"] div[role="radiogroup"] label:hover { background: rgba(99,102,241,.14); border-color: rgba(129,140,248,.45); }
section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) { background: rgba(99,102,241,.22); border-color: #818cf8; }
section[data-testid="stSidebar"] div[data-testid="stExpander"] details { background: rgba(255,255,255,.03); border-color: rgba(148,163,184,.18); }
section[data-testid="stSidebar"] .stButton > button { background: rgba(255,255,255,.06); border: 1px solid rgba(148,163,184,.25); color: #e2e8f0; }
section[data-testid="stSidebar"] .stButton > button:hover { border-color: #818cf8; color: #fff; }
.brand { display:flex; gap:10px; align-items:center; margin: 2px 0 18px; }
.brand .logo { width:38px; height:38px; border-radius:11px; background: var(--grad); display:grid; place-items:center;
   box-shadow: 0 6px 18px rgba(79,70,229,.45); font-size:19px; }
.brand b { display:block; color:#fff !important; font-size:1.02rem; letter-spacing:-.2px; }
.brand span { font-size:.74rem; color:#8b9ab5 !important; }
.side-h { font-size:.7rem !important; font-weight:700; letter-spacing:.12em; text-transform:uppercase; color:#7c8aa5 !important; margin: 6px 0 8px; }
.legend-row { display:flex; align-items:center; gap:10px; padding:6px 0; font-size:.88rem; }
.legend-row i { width:26px; height:6px; border-radius:99px; display:inline-block; box-shadow: 0 0 12px currentColor; }

/* ---------- hero ---------- */
.hero { position:relative; overflow:hidden; border-radius: 26px; padding: 34px 36px; margin-bottom: 18px; color:#fff;
   background: radial-gradient(700px 320px at 15% 0%, rgba(99,102,241,.55), transparent 60%),
               radial-gradient(600px 300px at 100% 100%, rgba(6,182,212,.35), transparent 60%), #0b1120;
   box-shadow: 0 30px 60px -30px rgba(15,23,42,.55); display:grid; grid-template-columns: 1.25fr 1fr; gap: 28px; align-items:center; }
.hero::before { content:""; position:absolute; inset:0; pointer-events:none; opacity:.35;
   background-image: linear-gradient(rgba(148,163,184,.12) 1px, transparent 1px), linear-gradient(90deg, rgba(148,163,184,.12) 1px, transparent 1px);
   background-size: 28px 28px; mask-image: radial-gradient(ellipse at 30% 40%, #000 30%, transparent 75%); }
.hero > * { position:relative; }
.hero .badge { display:inline-flex; gap:8px; align-items:center; font-size:.74rem; font-weight:700; letter-spacing:.06em; text-transform:uppercase;
   padding:5px 12px; border-radius:999px; background: rgba(255,255,255,.08); border: 1px solid rgba(255,255,255,.16); color:#c7d2fe; }
.hero .badge .live { width:7px; height:7px; border-radius:50%; background:#22c55e; box-shadow:0 0 0 0 rgba(34,197,94,.7); animation: pulse 1.8s infinite; }
@keyframes pulse { 0% { box-shadow:0 0 0 0 rgba(34,197,94,.7);} 70% { box-shadow:0 0 0 9px rgba(34,197,94,0);} 100% { box-shadow:0 0 0 0 rgba(34,197,94,0);} }
.hero h1 { color:#fff; margin: 14px 0 8px; font-size: 2.55rem !important; line-height:1.08; font-weight: 900; letter-spacing: -1.2px; padding:0; }
.hero h1 em { font-style:normal; background: linear-gradient(90deg,#a5b4fc,#67e8f9 60%,#a7f3d0); -webkit-background-clip:text; background-clip:text; color:transparent; }
.hero p.sub { color:#b6c2d9; margin: 0 0 18px; font-size: 1.02rem; max-width: 560px; line-height:1.55; }
.flow { display:flex; flex-wrap:wrap; gap:6px; align-items:center; margin-bottom: 20px; }
.flow span.node { background: rgba(255,255,255,.07); border: 1px solid rgba(255,255,255,.14); border-radius: 10px; padding: 5px 10px; font-size: .78rem; font-weight: 600; color:#e2e8f0; }
.flow span.arr { color:#6b7fa6; font-size:.8rem; }
.stats { display:flex; gap:26px; flex-wrap:wrap; }
.stats div b { display:block; font-size:1.45rem; font-weight:800; color:#fff; letter-spacing:-.5px; font-family:'JetBrains Mono', ui-monospace, monospace; }
.stats div span { font-size:.76rem; color:#8fa0bf; }
.scene { width:100%; filter: drop-shadow(0 20px 40px rgba(0,0,0,.35)); }
@media (max-width: 1000px) { .hero { grid-template-columns: 1fr; } .scene { max-width:420px; } }

/* ---------- stepper ---------- */
.steps { display:flex; align-items:center; gap:0; margin: 4px 0 18px; background: var(--card); border:1px solid var(--line); border-radius: 16px; padding: 12px 18px;
   box-shadow: 0 1px 2px rgba(15,23,42,.04); }
.step { display:flex; gap:10px; align-items:center; color:#94a3b8; font-weight:600; font-size:.9rem; white-space:nowrap; }
.step b { display:inline-grid; place-items:center; width:30px; height:30px; border-radius:50%; background:#eef2f7; color:#64748b; font-size:.82rem; transition: all .2s; }
.step.done { color:#0f172a; } .step.done b { background: #10b981; color:#fff; box-shadow: 0 4px 12px rgba(16,185,129,.35); }
.step.active { color:#1e1b4b; } .step.active b { background: var(--grad); color:#fff; box-shadow: 0 0 0 5px rgba(79,70,229,.15), 0 6px 16px rgba(79,70,229,.35); }
.step-line { flex:1; height:3px; margin: 0 14px; border-radius: 99px; background:#eef2f7; position:relative; overflow:hidden; }
.step-line.done::after { content:""; position:absolute; inset:0; background: linear-gradient(90deg,#10b981,#4f46e5); }

/* ---------- section headers ---------- */
.sec { display:flex; align-items:flex-end; justify-content:space-between; gap:12px; margin: 26px 0 12px; }
.sec h2 { margin:0; padding:0; font-size:1.45rem !important; font-weight:800; letter-spacing:-.5px; color: var(--ink); }
.sec h2 .ic { display:inline-grid; place-items:center; width:34px; height:34px; border-radius:10px; background: var(--grad); color:#fff; font-size:1rem;
   margin-right:10px; vertical-align: -6px; box-shadow: 0 6px 16px rgba(79,70,229,.3); }
.sec p { margin: 4px 0 0 44px; color: var(--mute); font-size:.9rem; }

/* ---------- cards & widgets ---------- */
div[data-testid="stVerticalBlockBorderWrapper"]:has(> div > div[data-testid="stVerticalBlock"]) { border-radius: var(--r); }
div[data-testid="stVerticalBlockBorderWrapper"] { background: var(--card); border-color: var(--line) !important; border-radius: var(--r) !important;
   box-shadow: 0 1px 2px rgba(15,23,42,.04), 0 8px 24px -12px rgba(15,23,42,.10); transition: box-shadow .2s, transform .2s; }
div[data-testid="stVerticalBlockBorderWrapper"]:hover { box-shadow: 0 1px 2px rgba(15,23,42,.05), 0 14px 32px -14px rgba(79,70,229,.22); }
div[data-testid="stExpander"] details { border-radius: var(--r); border-color: var(--line); background: rgba(255,255,255,.65); backdrop-filter: blur(6px); }
div[data-testid="stExpander"] summary { font-weight: 700; font-size: 1rem; }
div[data-testid="stExpander"] summary:hover { color: var(--brand); }
.stButton > button, .stDownloadButton > button { border-radius: 12px; font-weight: 600; border-color: #dbe2ee; transition: all .15s; }
.stButton > button:hover, .stDownloadButton > button:hover { border-color: var(--brand); color: var(--brand); transform: translateY(-1px);
   box-shadow: 0 6px 16px -8px rgba(79,70,229,.45); }
.stButton > button[kind="primary"] { font-weight: 800; letter-spacing:.2px; padding: .8rem 1.5rem; border: 0; color:#fff; background: var(--grad);
   background-size: 200% 100%; box-shadow: 0 10px 24px -10px rgba(79,70,229,.7); animation: sheen 6s ease infinite; }
.stButton > button[kind="primary"]:hover { color:#fff; transform: translateY(-2px); box-shadow: 0 16px 30px -12px rgba(79,70,229,.8); }
.stButton > button[kind="primary"]:disabled { background: #cbd5e1; box-shadow:none; animation:none; }
@keyframes sheen { 0%,100% { background-position: 0% 50%; } 50% { background-position: 100% 50%; } }
div[data-testid="stMetric"] { background: var(--card); border: 1px solid var(--line); border-radius: 14px; padding: 12px 16px; }
div[data-testid="stMetricValue"] { font-family: 'JetBrains Mono', ui-monospace, monospace; font-size: 1.45rem !important; }
div[data-testid="stMetricValue"] > div { overflow: visible; text-overflow: clip; white-space: nowrap; }
div[role="tablist"], div[data-baseweb="tab-list"] { gap: 6px; background: #eef2f8; padding: 5px; border-radius: 14px; width: fit-content; max-width:100%;
   overflow-x:auto; border: 0 !important; box-shadow: none !important; }
div[role="tablist"] > div:not([data-testid="stTab"]) { display:none; }
div[data-testid="stTab"], button[data-baseweb="tab"] { font-weight: 700; font-size: .92rem; border-radius: 10px; padding: 8px 16px !important; height:auto;
   background: transparent; border: 0 !important; transition: all .15s; }
div[data-testid="stTab"]:hover { color: var(--brand); }
div[data-testid="stTab"][aria-selected="true"], button[data-baseweb="tab"][aria-selected="true"] { background: #fff; color: var(--brand) !important;
   box-shadow: 0 2px 8px rgba(15,23,42,.10); }
div[data-testid="stTab"] p { font-weight: 700; }
div[data-baseweb="tab-highlight"], div[data-baseweb="tab-border"] { display:none; }
div[data-testid="stAlert"] { border-radius: 14px; }
.stSlider [role="slider"] { box-shadow: 0 0 0 4px rgba(79,70,229,.15); }

/* ---------- result cards ---------- */
.kpis { display:grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 14px; margin: 4px 0 8px; }
.kpi { position:relative; overflow:hidden; background: var(--card); border:1px solid var(--line); border-radius: 18px; padding: 16px 18px 14px;
   box-shadow: 0 1px 2px rgba(15,23,42,.04), 0 10px 26px -16px rgba(15,23,42,.18); transition: transform .2s, box-shadow .2s; }
.kpi:hover { transform: translateY(-3px); box-shadow: 0 18px 34px -18px var(--c); }
.kpi::before { content:""; position:absolute; inset:0 0 auto 0; height:4px; background: var(--c); }
.kpi::after { content:""; position:absolute; right:-40px; top:-40px; width:120px; height:120px; border-radius:50%; background: var(--c); opacity:.07; }
.kpi.best { border-color: rgba(16,185,129,.45); background: linear-gradient(180deg, rgba(16,185,129,.06), #fff 60%); }
.kpi .top { display:flex; justify-content:space-between; align-items:center; gap:8px; }
.kpi .n { font-size:.8rem; font-weight:700; color:#475569; }
.kpi .rank { font-size:.7rem; font-weight:800; padding:2px 8px; border-radius:99px; background:#f1f5f9; color:#475569; }
.kpi.best .rank { background:#10b981; color:#fff; }
.kpi .v { font-family:'JetBrains Mono', ui-monospace, monospace; font-size:2.1rem; font-weight:700; color: var(--ink); letter-spacing:-1px; line-height:1.25; margin-top:6px; }
.kpi .v small { font-family: Inter, sans-serif; font-size:.85rem; font-weight:600; color:#64748b; margin-left:4px; letter-spacing:0; }
.kpi .bar { height:7px; border-radius:99px; background:#eef2f7; margin: 10px 0 6px; overflow:hidden; }
.kpi .bar i { display:block; height:100%; border-radius:99px; background: var(--c); width: var(--w); animation: grow 1s cubic-bezier(.2,.8,.2,1); }
@keyframes grow { from { width: 0; } }
.kpi .s { font-size:.76rem; color:#64748b; min-height:1.1em; }
.kpi .s.good { color:#047857; font-weight:700; }
.chip { display:inline-flex; align-items:center; gap:6px; background:#fff; border:1px solid var(--line); color:#334155; border-radius:999px; padding:4px 12px;
   font-size:.78rem; font-weight:600; margin:0 6px 6px 0; box-shadow: 0 1px 2px rgba(15,23,42,.04); }
.chip::before { content:""; width:6px; height:6px; border-radius:50%; background: var(--brand); }

/* ---------- empty state ---------- */
.empty { margin-top: 18px; border-radius: 22px; padding: 26px; background: linear-gradient(135deg, rgba(79,70,229,.06), rgba(6,182,212,.06));
   border: 1px dashed rgba(79,70,229,.35); }
.empty h3 { margin:0 0 4px; color: var(--ink); font-weight:800; letter-spacing:-.3px; }
.empty > p { margin:0 0 16px; color: var(--mute); }
.tiles { display:grid; grid-template-columns: repeat(auto-fit, minmax(210px,1fr)); gap: 12px; }
.tile { background:#fff; border:1px solid var(--line); border-radius: 16px; padding: 16px; }
.tile .ic { font-size: 1.4rem; width:42px; height:42px; display:grid; place-items:center; border-radius: 12px; background:#eef2ff; margin-bottom: 8px; }
.tile b { display:block; color: var(--ink); margin-bottom: 2px; }
.tile span { color: var(--mute); font-size: .86rem; line-height:1.45; }
.foot-note { text-align:center; color:#94a3b8; font-size:.78rem; margin: 34px 0 8px; }
.foot-note b { color:#64748b; }
.hint { color:#6b7280; font-size:.92rem; }
.dot { display:inline-block; width:11px; height:11px; border-radius:50%; margin-right:8px; vertical-align:middle; }
</style>"""

# animated mini-scene for the hero: a person walks a loop, the camera's field of view sweeps, markers light up
SCENE = """<svg class="scene" viewBox="0 0 380 260" xmlns="http://www.w3.org/2000/svg">
 <defs>
  <linearGradient id="hg" x1="0" x2="1"><stop offset="0" stop-color="#818cf8"/><stop offset="1" stop-color="#22d3ee"/></linearGradient>
  <radialGradient id="fov" cx="0" cy="0.5" r="1"><stop offset="0" stop-color="#67e8f9" stop-opacity=".55"/><stop offset="1" stop-color="#67e8f9" stop-opacity="0"/></radialGradient>
  <filter id="glow"><feGaussianBlur stdDeviation="3" result="b"/><feMerge><feMergeNode in="b"/><feMergeNode in="SourceGraphic"/></feMerge></filter>
 </defs>
 <rect x="20" y="18" width="340" height="224" rx="14" fill="rgba(15,23,42,.65)" stroke="rgba(148,163,184,.35)" stroke-width="2"/>
 <g stroke="rgba(148,163,184,.10)">""" + "".join(f'<line x1="{x}" y1="18" x2="{x}" y2="242"/>' for x in range(48, 360, 28)) + \
    "".join(f'<line x1="20" y1="{y}" x2="360" y2="{y}"/>' for y in range(46, 242, 28)) + """</g>
 <path id="walk" d="M90,180 C80,110 120,70 190,72 C270,74 300,100 296,150 C292,196 240,204 190,196 C140,188 100,214 90,180 Z"
       fill="none" stroke="rgba(129,140,248,.35)" stroke-width="2" stroke-dasharray="5 6"/>
 <g>
  <g><rect x="80" y="12" width="13" height="13" rx="2" fill="#e2e8f0"/><rect x="84" y="16" width="5" height="5" fill="#0b1120"/>
   <animate attributeName="opacity" values="1;.35;.35;1" keyTimes="0;.3;.8;1" dur="9s" repeatCount="indefinite"/></g>
  <g><rect x="250" y="12" width="13" height="13" rx="2" fill="#e2e8f0"/><rect x="254" y="16" width="5" height="5" fill="#0b1120"/>
   <animate attributeName="opacity" values=".35;1;1;.35" keyTimes="0;.25;.45;.7" dur="9s" repeatCount="indefinite"/></g>
  <g><rect x="354" y="120" width="13" height="13" rx="2" fill="#e2e8f0"/><rect x="358" y="124" width="5" height="5" fill="#0b1120"/>
   <animate attributeName="opacity" values=".35;.35;1;1;.35" keyTimes="0;.35;.5;.65;1" dur="9s" repeatCount="indefinite"/></g>
  <g><rect x="190" y="236" width="13" height="13" rx="2" fill="#e2e8f0"/><rect x="194" y="240" width="5" height="5" fill="#0b1120"/>
   <animate attributeName="opacity" values=".35;.35;1;1;.35" keyTimes="0;.6;.72;.85;1" dur="9s" repeatCount="indefinite"/></g>
  <g><rect x="14" y="150" width="13" height="13" rx="2" fill="#e2e8f0"/><rect x="18" y="154" width="5" height="5" fill="#0b1120"/>
   <animate attributeName="opacity" values="1;.35;.35;1;1" keyTimes="0;.1;.8;.92;1" dur="9s" repeatCount="indefinite"/></g>
 </g>
 <path d="M90,180 C80,110 120,70 190,72" fill="none" stroke="url(#hg)" stroke-width="3" stroke-linecap="round" opacity=".0">
  <animate attributeName="opacity" values="0;.9;0" dur="9s" repeatCount="indefinite"/></path>
 <g filter="url(#glow)">
  <g>
   <path d="M0,0 L92,-34 A98,98 0 0,1 92,34 Z" fill="url(#fov)"/>
   <circle r="9" fill="#0b1120" stroke="url(#hg)" stroke-width="3"/>
   <circle r="3.5" fill="#fff"/>
   <animateMotion dur="9s" repeatCount="indefinite" rotate="auto"><mpath href="#walk"/></animateMotion>
  </g>
  <g opacity=".9">
   <circle r="5" fill="#34d399"/>
   <animateMotion dur="9s" begin="-0.25s" repeatCount="indefinite" rotate="auto"><mpath href="#walk"/></animateMotion>
  </g>
 </g>
 <g font-family="Inter, sans-serif" font-size="10" font-weight="700">
  <rect x="32" y="30" width="118" height="44" rx="9" fill="rgba(11,17,32,.85)" stroke="rgba(148,163,184,.3)"/>
  <circle cx="44" cy="44" r="4" fill="#34d399"/><text x="54" y="47" fill="#e2e8f0">EKF estimate</text>
  <circle cx="44" cy="61" r="4" fill="#fff" stroke="#818cf8" stroke-width="2"/><text x="54" y="64" fill="#e2e8f0">true position</text>
 </g>
</svg>"""

FLOW = ["Camera + IMU", "ArUco + PnP", "Error-state EKF", "Graph SLAM", "Marker map"]
TERMS = {
    "ATE": "Absolute trajectory error — average distance between the estimated and true position. Lower is better.",
    "Anchor": "A marker whose position is surveyed in advance. Seeing it pins the pose and removes drift.",
    "Landmark": "A marker whose position is unknown and learned by SLAM. It only helps when re-observed (loop closure).",
    "Drift": "Slow error growth from integrating noisy sensors. IMU-only drifts quadratically.",
    "Loop closure": "Re-seeing a marker after a long time, tying distant parts of the path together.",
    "Relocalisation": "Recovering the pose from a saved map after the system lost track or was powered off.",
    "χ² gating": "Rejects marker measurements that disagree statistically with the current estimate (false detections).",
}


def setup():
    st.markdown(CSS, unsafe_allow_html=True)


def hero():
    flow = '<span class="arr">→</span>'.join(f'<span class="node">{n}</span>' for n in FLOW)
    st.markdown(
        '<div class="hero"><div>'
        '<span class="badge"><span class="live"></span>Visual–inertial SLAM · ArUco anchors</span>'
        '<h1>Indoor positioning<br><em>that doesn’t drift.</em></h1>'
        '<p class="sub">A handheld camera + IMU, kept honest by printed ArUco markers on the walls. Shape a room, '
        'draw a walk and watch four estimators race against the ground truth.</p>'
        f'<div class="flow">{flow}</div>'
        '<div class="stats"><div><b>4</b><span>estimators compared</span></div>'
        '<div><b>~4 cm</b><span>error with anchors (sim)</span></div>'
        '<div><b>0</b><span>black-box SLAM libraries</span></div></div>'
        f'</div><div>{SCENE}</div></div>', unsafe_allow_html=True)


def sidebar_brand():
    st.markdown('<div class="brand"><div class="logo">📍</div><div><b>VISLAM-ArUco</b><span>IE415 · Control of Autonomous Systems</span></div></div>',
                unsafe_allow_html=True)


def side_heading(text):
    st.markdown(f'<div class="side-h">{text}</div>', unsafe_allow_html=True)


def stepper(has_res, src):
    labels = {"Design a path (simulate)": ("Design room & path", "Run estimators", "Explore results"),
              "Load saved dataset": ("Pick a dataset", "Run estimators", "Explore results"),
              "Phone over Wi-Fi": ("Connect & record on the phone", "Build the dataset", "Analyse it")}[src]
    active = 2 if has_res else 0
    parts = []
    for i, t in enumerate(labels):
        cls = "done" if i < active else "active" if i == active else ""
        parts.append(f'<div class="step {cls}"><b>{"✓" if i < active else i + 1}</b>{t}</div>')
        if i < len(labels) - 1:
            parts.append(f'<div class="step-line {"done" if i < active else ""}"></div>')
    st.markdown(f'<div class="steps">{"".join(parts)}</div>', unsafe_allow_html=True)


def section(title, icon, sub=""):
    st.markdown(f'<div class="sec"><div><h2><span class="ic">{icon}</span>{title}</h2>{f"<p>{sub}</p>" if sub else ""}</div></div>',
                unsafe_allow_html=True)


def kpi_cards(ate, ref="IMU only"):
    order = sorted(ate, key=ate.get)
    best = order[0]
    lo, hi = math.log10(max(min(ate.values()), 1e-4)), math.log10(max(max(ate.values()), 1e-4))
    cards = []
    for n, v in ate.items():
        rank = order.index(n) + 1
        sub, cls = "", ""
        if n == best:
            sub, cls = "★ most accurate", " good"
        elif ref in ate and n != ref and v < ate[ref]:
            sub = f"{(1 - v / ate[ref]) * 100:.0f} % less error than {ref}"
        elif n == ref:
            sub = "baseline · no camera"
        # accuracy bar: best method fills the bar, worst gets a sliver (log scale, errors span orders of magnitude)
        w = 100 if hi - lo < 1e-9 else 8 + 92 * (hi - math.log10(max(v, 1e-4))) / (hi - lo)
        val = f"{v * 100:.1f}<small>cm</small>" if v < 1 else f"{v:.2f}<small>m</small>"
        cards.append(f'<div class="kpi{" best" if n == best else ""}" style="--c:{COLORS.get(n, "#64748b")}; --w:{w:.0f}%">'
                     f'<div class="top"><div class="n">{n}</div><div class="rank">#{rank}</div></div>'
                     f'<div class="v">{val}</div><div class="bar"><i></i></div><div class="s{cls}">{sub}</div></div>')
    st.markdown(f'<div class="kpis">{"".join(cards)}</div>', unsafe_allow_html=True)


def chips(items):
    st.markdown("".join(f'<span class="chip">{i}</span>' for i in items if i), unsafe_allow_html=True)


def empty_state():
    st.markdown(
        '<div class="empty"><h3>Ready when you are</h3><p>Three steps from an empty room to a full localisation report — about 15 seconds of computing.</p>'
        '<div class="tiles">'
        '<div class="tile"><div class="ic">🏠</div><b>Shape the room</b><span>Pick a preset or drag walls and corners. Split a wall to build L, T or U rooms.</span></div>'
        '<div class="tile"><div class="ic">🔲</div><b>Stick markers on the walls</b><span>Place ArUco markers, set their height, and check the coverage heat-map.</span></div>'
        '<div class="tile"><div class="ic">🧭</div><b>Draw the walk</b><span>Drag nodes, click the line to bend it, or roll a random path.</span></div>'
        '<div class="tile"><div class="ic">▶</div><b>Simulate &amp; analyse</b><span>IMU-only, VIO, anchored EKF and graph SLAM — with replay, error plots and the map.</span></div>'
        '</div></div>', unsafe_allow_html=True)


def footer():
    st.markdown('<div class="foot-note">Built for <b>IE415 Control of Autonomous Systems</b> · error-state EKF and graph SLAM written from scratch · '
                'all numbers come from the simulator unless a real recording is loaded</div>', unsafe_allow_html=True)


def legend(methods):
    side_heading("Method colours")
    st.markdown("".join(f'<div class="legend-row"><i style="background:{COLORS.get(m, "#64748b")}; color:{COLORS.get(m, "#64748b")}"></i>{m}</div>'
                        for m in methods), unsafe_allow_html=True)


def glossary():
    with st.expander("📖 Glossary"):
        for k, v in TERMS.items():
            st.markdown(f"**{k}** — {v}")


def style_fig(f):
    f.update_layout(template="plotly_white", font=dict(family="Inter, system-ui, sans-serif", size=13, color="#1f2937"),
                    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#fbfcfe", hoverlabel=dict(font_size=12, bgcolor="#0b1120", font_color="#fff"))
    return f
