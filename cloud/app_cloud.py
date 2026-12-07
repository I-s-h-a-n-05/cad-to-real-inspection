"""
VIZGUARD AI — Cloud Showcase Command Center (Streamlit Community Cloud).

Features full UI parity with the local command center:
  - 60-FPS Interactive CAD-vs-Real X-Ray Split-Curtain & Auto-Sweep Laser Scanner
  - 300-DPI 3-Panel Executive Report with 2.6x Forensic Loupe Magnifier
  - Live Threshold Sliders (real-time PASS/FAIL verdict, KPI & Waterfall updates)
  - Animated SVG Circular Signal Gauges + Confidence Waterfall + PS2 3D Explorer

Local full-inference dashboard: `streamlit run app.py`
Cloud showcase dashboard:       `streamlit run cloud/app_cloud.py`
"""

from __future__ import annotations

import base64
import html
import json
from pathlib import Path
from typing import Any

import streamlit as st
import streamlit.components.v1 as components

REPO_ROOT = Path(__file__).resolve().parents[1]
OUTPUTS_DIR = REPO_ROOT / "outputs"

st.set_page_config(
    page_title="VIZGUARD AI • CAD-to-Real Inspection Command Center",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;600;700&display=swap');

:root {
    --bg-deep: #060A14;
    --bg-card: rgba(13, 21, 38, 0.75);
    --border-subtle: rgba(148, 163, 184, 0.16);
    --border-glow: rgba(0, 229, 255, 0.35);
    --cyan: #00E5FF;
    --emerald: #10B981;
    --crimson: #F43F5E;
    --amber: #F59E0B;
    --text-main: #E6EEF8;
}

.stApp {
    background-color: var(--bg-deep);
    background-image:
        radial-gradient(circle at 12% 8%, rgba(0, 229, 255, 0.09), transparent 36%),
        radial-gradient(circle at 88% 12%, rgba(99, 102, 241, 0.08), transparent 38%),
        linear-gradient(rgba(0, 229, 255, 0.03) 1px, transparent 1px),
        linear-gradient(90deg, rgba(0, 229, 255, 0.03) 1px, transparent 1px);
    background-size: 100% 100%, 100% 100%, 42px 42px, 42px 42px;
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    color: var(--text-main);
}

header[data-testid="stHeader"] {
    background: rgba(6, 10, 20, 0.65);
    backdrop-filter: blur(10px);
}
.block-container {
    padding-top: 1.4rem;
    padding-bottom: 3rem;
    max-width: 1520px;
}

section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, rgba(10, 17, 32, 0.96) 0%, rgba(6, 10, 20, 0.98) 100%);
    border-right: 1px solid rgba(0, 229, 255, 0.16);
}

@keyframes fadeSlideUp {
    from { opacity: 0; transform: translateY(14px); }
    to { opacity: 1; transform: translateY(0); }
}
@keyframes pulseBeacon {
    0%, 100% { box-shadow: 0 0 0 0 rgba(16, 185, 129, 0.7); }
    50% { box-shadow: 0 0 0 8px rgba(16, 185, 129, 0); }
}
@keyframes pulseFail {
    0%, 100% { box-shadow: 0 0 18px rgba(244, 63, 94, 0.22); }
    50% { box-shadow: 0 0 32px rgba(244, 63, 94, 0.48); }
}
@keyframes shimmerBorder {
    0% { background-position: 0% 50%; }
    50% { background-position: 100% 50%; }
    100% { background-position: 0% 50%; }
}
@keyframes spinSlow {
    from { transform: rotate(0deg); }
    to { transform: rotate(360deg); }
}

.hero-shell {
    position: relative;
    border-radius: 18px;
    padding: 1.45rem 1.85rem;
    margin-bottom: 1.2rem;
    background: linear-gradient(135deg, rgba(13, 23, 44, 0.88) 0%, rgba(8, 13, 27, 0.92) 100%);
    border: 1px solid rgba(0, 229, 255, 0.24);
    backdrop-filter: blur(18px);
    box-shadow: 0 20px 50px rgba(0, 0, 0, 0.45), inset 0 1px 0 rgba(255, 255, 255, 0.06);
    animation: fadeSlideUp 0.55s ease-out;
    overflow: hidden;
}
.hero-shell::before {
    content: "";
    position: absolute;
    top: 0; left: 0; right: 0; height: 3px;
    background: linear-gradient(90deg, #00E5FF, #6366F1, #10B981, #00E5FF);
    background-size: 300% 100%;
    animation: shimmerBorder 6s linear infinite;
}
.hero-flex { display: flex; align-items: center; justify-content: space-between; gap: 1.25rem; flex-wrap: wrap; }
.hero-brand { display: flex; align-items: center; gap: 1rem; }
.reticle-icon { width: 50px; height: 50px; flex-shrink: 0; animation: spinSlow 24s linear infinite; }
.hero-kicker {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem; font-weight: 700; letter-spacing: 0.16em;
    color: var(--cyan); text-transform: uppercase; margin-bottom: 0.25rem;
}
.hero-title {
    font-size: 1.7rem; font-weight: 800; letter-spacing: -0.02em; margin: 0;
    background: linear-gradient(90deg, #FFFFFF 0%, #BAE6FD 55%, #00E5FF 100%);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
}
.hero-sub { font-size: 0.88rem; color: #94A3B8; margin: 0.25rem 0 0 0; }
.pill-row { display: flex; align-items: center; gap: 0.5rem; flex-wrap: wrap; }
.tech-pill {
    font-family: 'JetBrains Mono', monospace; font-size: 0.72rem; font-weight: 600;
    padding: 0.32rem 0.7rem; border-radius: 999px;
    background: rgba(15, 23, 42, 0.85); border: 1px solid rgba(0, 229, 255, 0.25); color: #CFFAFE;
}
.live-pill {
    display: inline-flex; align-items: center; gap: 0.45rem;
    font-family: 'JetBrains Mono', monospace; font-size: 0.72rem; font-weight: 700;
    padding: 0.32rem 0.8rem; border-radius: 999px;
    background: rgba(16, 185, 129, 0.12); border: 1px solid rgba(16, 185, 129, 0.45); color: #6EE7B7;
}
.live-dot { width: 8px; height: 8px; border-radius: 50%; background: #10B981; animation: pulseBeacon 2s infinite; }

.verdict-bar {
    display: flex; align-items: center; justify-content: space-between;
    flex-wrap: wrap; gap: 1rem; padding: 0.9rem 1.35rem; border-radius: 14px;
    margin-bottom: 1.15rem; animation: fadeSlideUp 0.6s ease-out;
}
.verdict-pass {
    background: linear-gradient(90deg, rgba(16, 185, 129, 0.16) 0%, rgba(13, 21, 38, 0.82) 100%);
    border: 1px solid rgba(16, 185, 129, 0.45);
    box-shadow: 0 0 24px rgba(16, 185, 129, 0.14);
}
.verdict-fail {
    background: linear-gradient(90deg, rgba(244, 63, 94, 0.18) 0%, rgba(13, 21, 38, 0.85) 100%);
    border: 1px solid rgba(244, 63, 94, 0.5);
    animation: fadeSlideUp 0.6s ease-out, pulseFail 3.2s ease-in-out infinite;
}
.verdict-badge {
    font-family: 'JetBrains Mono', monospace; font-size: 0.88rem; font-weight: 800;
    letter-spacing: 0.08em; padding: 0.32rem 0.85rem; border-radius: 8px;
}
.badge-pass { background: #10B981; color: #022C22; }
.badge-fail { background: #F43F5E; color: #FFF1F2; }
.telemetry-strip { display: flex; gap: 1.15rem; flex-wrap: wrap; font-family: 'JetBrains Mono', monospace; font-size: 0.78rem; color: #CBD5E1; }
.telemetry-strip b { color: #00E5FF; }

.kpi-grid { display: grid; grid-template-columns: repeat(6, minmax(0, 1fr)); gap: 0.85rem; margin-bottom: 1.35rem; }
@media (max-width: 1100px) { .kpi-grid { grid-template-columns: repeat(3, minmax(0, 1fr)); } }
.kpi-card {
    background: var(--bg-card); border: 1px solid var(--border-subtle); border-radius: 14px;
    padding: 1rem 1.1rem; backdrop-filter: blur(14px);
    transition: transform 0.22s ease, border-color 0.22s ease, box-shadow 0.22s ease;
    animation: fadeSlideUp 0.65s ease-out;
}
.kpi-card:hover { transform: translateY(-4px); border-color: var(--border-glow); box-shadow: 0 12px 30px rgba(0, 229, 255, 0.12); }
.kpi-label { font-family: 'JetBrains Mono', monospace; font-size: 0.68rem; letter-spacing: 0.12em; text-transform: uppercase; color: #94A3B8; margin-bottom: 0.35rem; }
.kpi-value { font-size: 1.9rem; font-weight: 800; line-height: 1.05; font-family: 'JetBrains Mono', monospace; }
.kpi-foot { font-size: 0.73rem; color: #64748B; margin-top: 0.35rem; }
.c-cyan { color: #00E5FF; } .c-green { color: #34D399; } .c-red { color: #FB7185; } .c-amber { color: #FBBF24; } .c-slate { color: #94A3B8; }

.stTabs [data-baseweb="tab-list"] {
    gap: 0.5rem; background: rgba(13, 21, 38, 0.7); padding: 0.4rem;
    border-radius: 14px; border: 1px solid rgba(148, 163, 184, 0.14);
}
.stTabs [data-baseweb="tab"] { border-radius: 10px; padding: 0.6rem 1.15rem; color: #94A3B8; font-weight: 600; font-size: 0.88rem; }
.stTabs [aria-selected="true"] {
    background: linear-gradient(135deg, rgba(0, 229, 255, 0.18), rgba(99, 102, 241, 0.2)) !important;
    color: #FFFFFF !important; border: 1px solid rgba(0, 229, 255, 0.38) !important;
    box-shadow: 0 0 18px rgba(0, 229, 255, 0.16);
}

.sidebar-brand {
    padding: 0.9rem 1rem; border-radius: 12px;
    background: linear-gradient(135deg, rgba(0, 229, 255, 0.12), rgba(99, 102, 241, 0.12));
    border: 1px solid rgba(0, 229, 255, 0.25); margin-bottom: 1rem;
}
.sidebar-brand-title { font-family: 'JetBrains Mono', monospace; font-weight: 800; font-size: 0.92rem; color: #E0F2FE; letter-spacing: 0.06em; }
.sidebar-brand-sub { font-size: 0.74rem; color: #94A3B8; margin-top: 0.2rem; }

.stDownloadButton > button {
    background: rgba(15, 23, 42, 0.85); border: 1px solid rgba(0, 229, 255, 0.3);
    color: #E0F2FE; font-weight: 600; border-radius: 10px;
}
.stDownloadButton > button:hover { border-color: #00E5FF; background: rgba(0, 229, 255, 0.14); }
</style>
"""


@st.cache_data(max_entries=32)
def discover_reports() -> dict[str, dict[str, dict[str, Path]]]:
    """Discover precomputed JSON, 3-panel PNG, and X-Ray CAD/Real JPEG assets under outputs/."""
    catalog: dict[str, dict[str, dict[str, Path]]] = {}
    if not OUTPUTS_DIR.exists():
        return catalog
    for case_dir in sorted(OUTPUTS_DIR.iterdir()):
        if not case_dir.is_dir():
            continue
        entries: dict[str, dict[str, Path]] = {}
        for json_path in sorted(case_dir.glob("*_report.json")):
            stem = json_path.name.replace("_report.json", "")
            entries[stem] = {
                "json": json_path,
                "panel": case_dir / f"{stem}_inspection_panel.png",
                "xray_cad": case_dir / f"{stem}_xray_cad.jpg",
                "xray_real": case_dir / f"{stem}_xray_real.jpg",
            }
        if entries:
            catalog[case_dir.name] = entries
    return catalog


@st.cache_data(max_entries=32)
def load_json_report(path_str: str) -> dict[str, Any]:
    return json.loads(Path(path_str).read_text(encoding="utf-8"))


@st.cache_data(max_entries=24)
def load_file_b64(path_str: str) -> str:
    return base64.b64encode(Path(path_str).read_bytes()).decode("ascii")


def reclassify_json_report(raw: dict[str, Any], present_min: float, absent_max: float) -> dict[str, Any]:
    """Recompute PRESENT / ABSENT / UNCERTAIN live from thresholds while preserving OCCLUDED_IN_VIEW."""
    parts_out: list[dict[str, Any]] = []
    counts = {"PRESENT": 0, "ABSENT": 0, "UNCERTAIN": 0, "OCCLUDED_IN_VIEW": 0}
    for p in raw.get("parts", []):
        p_copy = dict(p)
        if p_copy.get("status") != "OCCLUDED_IN_VIEW":
            score = float(p_copy.get("confidence", 0.0))
            if score >= present_min:
                p_copy["status"] = "PRESENT"
            elif score <= absent_max:
                p_copy["status"] = "ABSENT"
            else:
                p_copy["status"] = "UNCERTAIN"
        counts[p_copy["status"]] = counts.get(p_copy["status"], 0) + 1
        parts_out.append(p_copy)

    overall_pass = counts["ABSENT"] == 0 and counts["UNCERTAIN"] == 0
    out = dict(raw)
    out["parts"] = parts_out
    out["summary"] = {
        "overall_status": "PASS" if overall_pass else "FAIL",
        "total_parts": len(parts_out),
        "inspectable_parts": len(parts_out) - counts["OCCLUDED_IN_VIEW"],
        **counts,
    }
    return out


def render_interactive_xray_scanner(cad_b64: str, real_b64: str, image_name: str, verdict: str) -> None:
    """60-FPS Interactive CAD-vs-Real Split-Curtain & Auto-Sweep Laser Scanner."""
    template = """
    <!DOCTYPE html>
    <html>
    <head>
    <style>
      * { box-sizing: border-box; margin: 0; padding: 0; font-family: 'Inter', system-ui, sans-serif; }
      body { background: transparent; color: #E6EEF8; overflow: hidden; }
      .scanner-card {
        background: linear-gradient(145deg, rgba(13, 21, 38, 0.92), rgba(7, 11, 22, 0.96));
        border: 1px solid rgba(0, 229, 255, 0.28);
        border-radius: 16px;
        padding: 14px;
        box-shadow: 0 20px 50px rgba(0,0,0,0.5);
      }
      .toolbar {
        display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 10px;
        margin-bottom: 12px; padding-bottom: 10px; border-bottom: 1px solid rgba(148, 163, 184, 0.16);
      }
      .tb-left { display: flex; align-items: center; gap: 10px; }
      .tb-title { font-family: monospace; font-size: 13px; font-weight: 700; color: #00E5FF; letter-spacing: 0.08em; }
      .tb-sub { font-size: 12px; color: #94A3B8; }
      .controls { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }
      .btn {
        cursor: pointer; border: 1px solid rgba(0, 229, 255, 0.4);
        background: rgba(0, 229, 255, 0.12); color: #E0F2FE;
        font-size: 12px; font-weight: 600; padding: 6px 12px; border-radius: 8px;
        transition: all 0.2s ease;
      }
      .btn:hover { background: rgba(0, 229, 255, 0.24); box-shadow: 0 0 14px rgba(0, 229, 255, 0.35); }
      .btn.active { background: #00E5FF; color: #04101D; font-weight: 800; box-shadow: 0 0 18px rgba(0, 229, 255, 0.65); }
      .slider-wrap { display: flex; align-items: center; gap: 7px; font-size: 11px; font-family: monospace; color: #CBD5E1; }
      input[type=range] { accent-color: #00E5FF; width: 105px; cursor: pointer; }

      .stage {
        position: relative; width: 100%; height: 490px; border-radius: 12px;
        overflow: hidden; background: #040710; border: 1px solid rgba(0, 229, 255, 0.2);
        user-select: none; cursor: ew-resize;
      }
      .stage img { position: absolute; inset: 0; width: 100%; height: 100%; object-fit: contain; pointer-events: none; }
      .cad-layer { position: absolute; inset: 0; clip-path: inset(0 50% 0 0); }
      .laser-line {
        position: absolute; top: 0; bottom: 0; left: 50%; width: 2px;
        background: #00E5FF; box-shadow: 0 0 12px #00E5FF, 0 0 28px rgba(0, 229, 255, 0.9);
        pointer-events: none; transform: translateX(-1px);
      }
      .laser-handle {
        position: absolute; top: 50%; left: 50%; transform: translate(-50%, -50%);
        width: 40px; height: 40px; border-radius: 50%;
        background: rgba(6, 10, 20, 0.88); border: 2px solid #00E5FF;
        box-shadow: 0 0 18px rgba(0, 229, 255, 0.7);
        display: flex; align-items: center; justify-content: center;
        color: #00E5FF; font-weight: 800; font-size: 14px; pointer-events: none;
      }
      .corner-tag {
        position: absolute; top: 12px; padding: 5px 11px; border-radius: 8px;
        font-family: monospace; font-size: 11px; font-weight: 700; letter-spacing: 0.08em;
        backdrop-filter: blur(8px); pointer-events: none;
      }
      .tag-left { left: 12px; background: rgba(0, 229, 255, 0.16); border: 1px solid rgba(0, 229, 255, 0.45); color: #CFFAFE; }
      .tag-right { right: 12px; background: rgba(16, 185, 129, 0.18); border: 1px solid rgba(16, 185, 129, 0.45); color: #D1FAE5; }
      .hud-footer {
        position: absolute; bottom: 10px; left: 50%; transform: translateX(-50%);
        background: rgba(6, 10, 20, 0.78); border: 1px solid rgba(148, 163, 184, 0.25);
        border-radius: 999px; padding: 4px 14px; font-family: monospace; font-size: 11px; color: #CBD5E1; pointer-events: none;
      }
    </style>
    </head>
    <body>
      <div class="scanner-card">
        <div class="toolbar">
          <div class="tb-left">
            <span class="tb-title">⚡ X-RAY DIGITAL TWIN COMPARATOR</span>
            <span class="tb-sub">__IMG_NAME__ • __VERDICT__</span>
          </div>
          <div class="controls">
            <button id="sweepBtn" class="btn active">❚❚ PAUSE LASER SCAN</button>
            <button id="centerBtn" class="btn">50 / 50 SPLIT</button>
            <div class="slider-wrap">
              <span>X-RAY BLEND</span>
              <input id="opacitySlider" type="range" min="0" max="100" value="100" />
              <span id="opVal">100%</span>
            </div>
          </div>
        </div>
        <div id="stage" class="stage">
          <img src="data:image/jpeg;base64,__REAL_B64__" alt="Real Inspection Overlay" />
          <div id="cadLayer" class="cad-layer">
            <img id="cadImg" src="data:image/jpeg;base64,__CAD_B64__" alt="CAD Blueprint" />
          </div>
          <div id="laserLine" class="laser-line"></div>
          <div id="laserHandle" class="laser-handle">↔</div>
          <div class="corner-tag tag-left">CAD DIGITAL TWIN</div>
          <div class="corner-tag tag-right">REAL QA OVERLAY</div>
          <div class="hud-footer">Drag anywhere across the frame or toggle Auto Laser Scan</div>
        </div>
      </div>
      <script>
        const stage = document.getElementById('stage');
        const cadLayer = document.getElementById('cadLayer');
        const cadImg = document.getElementById('cadImg');
        const laserLine = document.getElementById('laserLine');
        const laserHandle = document.getElementById('laserHandle');
        const sweepBtn = document.getElementById('sweepBtn');
        const centerBtn = document.getElementById('centerBtn');
        const opacitySlider = document.getElementById('opacitySlider');
        const opVal = document.getElementById('opVal');

        let pct = 50, sweeping = true, dir = 0.42, dragging = false;

        function setSplit(p) {
          pct = Math.max(2, Math.min(98, p));
          cadLayer.style.clipPath = `inset(0 ${100 - pct}% 0 0)`;
          laserLine.style.left = `${pct}%`;
          laserHandle.style.left = `${pct}%`;
        }
        function animate() {
          if (sweeping && !dragging) {
            pct += dir;
            if (pct >= 92) { pct = 92; dir = -Math.abs(dir); }
            if (pct <= 8)  { pct = 8;  dir =  Math.abs(dir); }
            setSplit(pct);
          }
          requestAnimationFrame(animate);
        }
        requestAnimationFrame(animate);

        function updateFromEvent(e) {
          const rect = stage.getBoundingClientRect();
          const clientX = e.touches ? e.touches[0].clientX : e.clientX;
          setSplit(((clientX - rect.left) / rect.width) * 100);
        }
        stage.addEventListener('mousedown', (e) => { dragging = true; sweeping = false; sweepBtn.classList.remove('active'); sweepBtn.textContent = '▶ AUTO LASER SCAN'; updateFromEvent(e); });
        window.addEventListener('mousemove', (e) => { if (dragging) updateFromEvent(e); });
        window.addEventListener('mouseup', () => { dragging = false; });
        stage.addEventListener('touchstart', (e) => { dragging = true; sweeping = false; sweepBtn.classList.remove('active'); updateFromEvent(e); }, {passive: true});
        window.addEventListener('touchmove', (e) => { if (dragging) updateFromEvent(e); }, {passive: true});
        window.addEventListener('touchend', () => { dragging = false; });

        sweepBtn.addEventListener('click', () => {
          sweeping = !sweeping;
          sweepBtn.classList.toggle('active', sweeping);
          sweepBtn.textContent = sweeping ? '❚❚ PAUSE LASER SCAN' : '▶ AUTO LASER SCAN';
        });
        centerBtn.addEventListener('click', () => {
          sweeping = false; sweepBtn.classList.remove('active'); sweepBtn.textContent = '▶ AUTO LASER SCAN'; setSplit(50);
        });
        opacitySlider.addEventListener('input', () => {
          const v = opacitySlider.value; cadImg.style.opacity = (v / 100).toString(); opVal.textContent = `${v}%`;
        });
      </script>
    </body>
    </html>
    """
    rendered = (
        template
        .replace("__CAD_B64__", cad_b64)
        .replace("__REAL_B64__", real_b64)
        .replace("__IMG_NAME__", html.escape(image_name))
        .replace("__VERDICT__", html.escape(verdict))
    )
    components.html(rendered, height=585, scrolling=False)


def render_magnifier_viewer(panel_b64: str, title: str, verdict: str) -> None:
    """Interactive HTML5 2.6x loupe magnifier over the 300-DPI 3-panel executive report."""
    template = """
    <!DOCTYPE html>
    <html><head><style>
      * { box-sizing: border-box; margin: 0; padding: 0; font-family: 'Inter', system-ui, sans-serif; }
      body { background: transparent; color: #E6EEF8; overflow: hidden; }
      .frame { background: linear-gradient(145deg, rgba(13, 21, 38, 0.92), rgba(7, 11, 22, 0.96)); border: 1px solid rgba(0, 229, 255, 0.28); border-radius: 16px; padding: 12px 14px 14px 14px; }
      .bar { display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 10px; margin-bottom: 10px; padding-bottom: 8px; border-bottom: 1px solid rgba(148, 163, 184, 0.16); }
      .bar-title { font-family: monospace; font-size: 12.5px; font-weight: 700; color: #00E5FF; letter-spacing: 0.08em; }
      .bar-hint { font-size: 11.5px; color: #94A3B8; font-family: monospace; }
      .stage { position: relative; width: 100%; border-radius: 10px; overflow: hidden; cursor: crosshair; background: #0B1120; border: 1px solid rgba(0, 229, 255, 0.2); }
      .stage img { width: 100%; display: block; border-radius: 10px; }
      .lens { position: absolute; width: 210px; height: 210px; border-radius: 50%; border: 2.5px solid #00E5FF; box-shadow: 0 0 24px rgba(0, 229, 255, 0.65), inset 0 0 18px rgba(0,0,0,0.45); pointer-events: none; display: none; background-repeat: no-repeat; }
    </style></head><body>
      <div class="frame">
        <div class="bar">
          <span class="bar-title">🔍 PUBLICATION-GRADE 300-DPI 3-PANEL QA REPORT — __TITLE__ (__VERDICT__)</span>
          <span class="bar-hint">Hover anywhere on image to activate 2.6× Forensic Zoom Loupe</span>
        </div>
        <div id="stage" class="stage">
          <img id="img" src="data:image/png;base64,__IMG_B64__" alt="3-Panel Inspection Report" />
          <div id="lens" class="lens"></div>
        </div>
      </div>
      <script>
        const stage = document.getElementById('stage'), img = document.getElementById('img'), lens = document.getElementById('lens'), zoom = 2.6;
        stage.addEventListener('mousemove', (e) => {
          const rect = img.getBoundingClientRect(), x = e.clientX - rect.left, y = e.clientY - rect.top;
          if (x < 0 || y < 0 || x > rect.width || y > rect.height) { lens.style.display = 'none'; return; }
          lens.style.display = 'block';
          lens.style.left = (x - lens.offsetWidth / 2) + 'px';
          lens.style.top = (y - lens.offsetHeight / 2) + 'px';
          lens.style.backgroundImage = `url(${img.src})`;
          lens.style.backgroundSize = `${rect.width * zoom}px ${rect.height * zoom}px`;
          lens.style.backgroundPosition = `-${x * zoom - lens.offsetWidth / 2}px -${y * zoom - lens.offsetHeight / 2}px`;
        });
        stage.addEventListener('mouseleave', () => { lens.style.display = 'none'; });
      </script>
    </body></html>
    """
    rendered = (
        template
        .replace("__IMG_B64__", panel_b64)
        .replace("__TITLE__", html.escape(title))
        .replace("__VERDICT__", html.escape(verdict))
    )
    components.html(rendered, height=620, scrolling=False)


def render_animated_signal_gauges(part: dict[str, Any], present_min: float, absent_max: float) -> None:
    scores = part.get("scores", {}) or {}
    d_val = float(scores.get("dinov2") or 0.0)
    s_val = float(scores.get("sam2") or 0.0)
    e_val = float(scores.get("edge") or 0.0)
    f_val = float(part.get("confidence", 0.0))
    status = str(part.get("status", "UNCERTAIN"))
    status_color = "#10B981" if status == "PRESENT" else "#F43F5E" if status == "ABSENT" else "#F59E0B"

    def _gauge(title: str, subtitle: str, val: float, color: str) -> str:
        vc = max(0.0, min(1.0, val))
        circ = 2 * 3.14159 * 42
        offset = circ * (1.0 - vc)
        return f"""
        <div class="g-card">
          <svg viewBox="0 0 104 104" class="g-svg">
            <circle cx="52" cy="52" r="42" class="g-track"/>
            <circle cx="52" cy="52" r="42" class="g-fill"
              style="stroke:{color}; stroke-dasharray:{circ:.2f}; stroke-dashoffset:{offset:.2f}; filter:drop-shadow(0 0 8px {color});"/>
            <text x="52" y="50" text-anchor="middle" class="g-num">{val:.3f}</text>
            <text x="52" y="65" text-anchor="middle" class="g-pct">{val*100:.0f}%</text>
          </svg>
          <div class="g-title">{title}</div>
          <div class="g-sub">{subtitle}</div>
        </div>
        """

    gauges_html = f"""
    <!DOCTYPE html>
    <html><head><style>
      * {{ box-sizing: border-box; margin: 0; padding: 0; font-family: 'Inter', system-ui, sans-serif; }}
      body {{ background: transparent; color: #E6EEF8; }}
      .grid {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin-bottom: 14px; }}
      .g-card {{ background: rgba(13, 21, 38, 0.85); border: 1px solid rgba(148, 163, 184, 0.18); border-radius: 14px; padding: 14px 10px; text-align: center; }}
      .g-svg {{ width: 98px; height: 98px; }}
      .g-track {{ fill: none; stroke: rgba(148, 163, 184, 0.14); stroke-width: 8; }}
      .g-fill {{ fill: none; stroke-width: 8; stroke-linecap: round; transform: rotate(-90deg); transform-origin: 50% 50%; }}
      .g-num {{ fill: #FFFFFF; font-family: monospace; font-size: 16px; font-weight: 800; }}
      .g-pct {{ fill: #94A3B8; font-family: monospace; font-size: 10px; }}
      .g-title {{ font-size: 12px; font-weight: 700; margin-top: 4px; color: #E2E8F0; }}
      .g-sub {{ font-size: 10px; color: #94A3B8; margin-top: 2px; font-family: monospace; }}
      .track-box {{ background: rgba(13, 21, 38, 0.85); border: 1px solid rgba(148, 163, 184, 0.18); border-radius: 12px; padding: 12px 16px; }}
      .track-head {{ display: flex; justify-content: space-between; font-size: 11px; font-family: monospace; margin-bottom: 8px; color: #CBD5E1; }}
      .bar-bg {{ position: relative; height: 14px; border-radius: 999px; background: linear-gradient(90deg, rgba(244,63,94,0.35) 0%, rgba(245,158,11,0.35) 50%, rgba(16,185,129,0.35) 100%); }}
      .marker {{ position: absolute; top: -4px; bottom: -4px; width: 2px; }}
      .m-abs {{ left: {absent_max*100:.1f}%; background: #F43F5E; }}
      .m-pres {{ left: {present_min*100:.1f}%; background: #10B981; }}
      .dot-score {{ position: absolute; top: 50%; left: {max(1.0, min(99.0, f_val*100)):.1f}%; transform: translate(-50%, -50%); width: 18px; height: 18px; border-radius: 50%; background: {status_color}; border: 2px solid #FFFFFF; box-shadow: 0 0 14px {status_color}; }}
    </style></head><body>
      <div class="grid">
        {_gauge("FUSED ENSEMBLE", status, f_val, status_color)}
        {_gauge("DINOV2 SEMANTIC", "ViT-S/14 Dense Patch", d_val, "#00E5FF")}
        {_gauge("SAM 2.1 GEOMETRY", "Prompted IoU + BF1", s_val, "#818CF8")}
        {_gauge("DIRECTIONAL EDGE", "CLAHE Sobel Match", e_val, "#38BDF8")}
      </div>
      <div class="track-box">
        <div class="track-head">
          <span>DECISION SPECTRUM (0.00 → 1.00)</span>
          <span>ABSENT ≤ {absent_max:.2f} &nbsp;|&nbsp; PRESENT ≥ {present_min:.2f}</span>
        </div>
        <div class="bar-bg"><div class="marker m-abs"></div><div class="marker m-pres"></div><div class="dot-score"></div></div>
      </div>
    </body></html>
    """
    components.html(gauges_html, height=238, scrolling=False)


def render_signal_waterfall_chart(parts: list[dict[str, Any]], present_min: float, absent_max: float) -> None:
    inspectable = sorted(
        [p for p in parts if p.get("status") != "OCCLUDED_IN_VIEW"],
        key=lambda x: float(x.get("confidence", 0.0)),
    )
    rows_html = []
    for p in inspectable:
        st_val = p.get("status", "UNCERTAIN")
        c = "#10B981" if st_val == "PRESENT" else "#F43F5E" if st_val == "ABSENT" else "#F59E0B"
        sc = p.get("scores", {}) or {}
        d, s, e = float(sc.get("dinov2") or 0.0), float(sc.get("sam2") or 0.0), float(sc.get("edge") or 0.0)
        conf = float(p.get("confidence", 0.0))
        name = str(p.get("name", ""))
        short_name = html.escape(name[:34] + ("…" if len(name) > 34 else ""))
        rows_html.append(
            f"""
            <div class="wf-row">
              <div class="wf-id">ID {int(p.get('stencil_value', 0)):02d}</div>
              <div class="wf-name">{short_name}</div>
              <div class="wf-bar-wrap">
                <div class="wf-line abs" style="left:{absent_max*100:.1f}%"></div>
                <div class="wf-line pres" style="left:{present_min*100:.1f}%"></div>
                <div class="wf-bar" style="width:{max(2.0, conf*100):.1f}%; background:linear-gradient(90deg, {c}88, {c}); box-shadow:0 0 12px {c}55;"></div>
              </div>
              <div class="wf-score" style="color:{c}">{conf:.3f}</div>
              <div class="wf-sigs">D:{d:.2f} · S:{s:.2f} · E:{e:.2f}</div>
            </div>
            """
        )

    height = max(260, 75 + len(inspectable) * 34)
    chart_html = f"""
    <!DOCTYPE html>
    <html><head><style>
      * {{ box-sizing: border-box; margin: 0; padding: 0; font-family: 'Inter', system-ui, sans-serif; }}
      body {{ background: transparent; color: #E6EEF8; }}
      .wf-shell {{ background: rgba(13, 21, 38, 0.85); border: 1px solid rgba(148, 163, 184, 0.18); border-radius: 14px; padding: 16px; }}
      .wf-head {{ display: flex; justify-content: space-between; align-items: center; margin-bottom: 12px; font-family: monospace; font-size: 12px; color: #94A3B8; }}
      .wf-head b {{ color: #00E5FF; }}
      .wf-row {{ display: grid; grid-template-columns: 52px 230px 1fr 56px 155px; align-items: center; gap: 10px; padding: 6px 8px; border-radius: 8px; }}
      .wf-row:hover {{ background: rgba(0, 229, 255, 0.08); }}
      .wf-id {{ font-family: monospace; font-size: 11px; font-weight: 700; color: #00E5FF; }}
      .wf-name {{ font-size: 12px; color: #E2E8F0; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}
      .wf-bar-wrap {{ position: relative; height: 14px; background: rgba(15, 23, 42, 0.9); border-radius: 999px; overflow: hidden; }}
      .wf-bar {{ height: 100%; border-radius: 999px; }}
      .wf-line {{ position: absolute; top: 0; bottom: 0; width: 1.5px; z-index: 2; opacity: 0.85; }}
      .wf-line.abs {{ background: #F43F5E; }} .wf-line.pres {{ background: #10B981; }}
      .wf-score {{ font-family: monospace; font-size: 12px; font-weight: 800; text-align: right; }}
      .wf-sigs {{ font-family: monospace; font-size: 11px; color: #94A3B8; text-align: right; }}
    </style></head><body>
      <div class="wf-shell">
        <div class="wf-head">
          <span><b>MULTI-SIGNAL CONFIDENCE WATERFALL</b> (Lowest → Highest)</span>
          <span><span style="color:#F43F5E;">│</span> ABSENT ≤ {absent_max:.2f} &nbsp;&nbsp; <span style="color:#10B981;">│</span> PRESENT ≥ {present_min:.2f}</span>
        </div>
        {''.join(rows_html)}
      </div>
    </body></html>
    """
    components.html(chart_html, height=height, scrolling=True)


def render_ps2_architecture_explorer() -> None:
    ps2_html = """
    <!DOCTYPE html>
    <html><head><style>
      * { box-sizing: border-box; margin: 0; padding: 0; font-family: 'Inter', system-ui, sans-serif; }
      body { background: transparent; color: #E6EEF8; }
      .wrap { display: flex; flex-direction: column; gap: 16px; }
      .card { background: rgba(13, 21, 38, 0.88); border: 1px solid rgba(0, 229, 255, 0.22); border-radius: 16px; padding: 18px 20px; }
      .kicker { font-family: monospace; font-size: 11px; color: #00E5FF; letter-spacing: 0.14em; font-weight: 700; margin-bottom: 6px; }
      h2 { font-size: 18px; margin-bottom: 8px; color: #FFFFFF; }
      p { font-size: 13px; color: #CBD5E1; line-height: 1.55; }
      .tier-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 14px; }
      .tier-box { background: rgba(8, 13, 27, 0.85); border: 1px solid rgba(148, 163, 184, 0.2); border-radius: 14px; padding: 16px; }
      .tier-tag { display: inline-block; font-family: monospace; font-size: 11px; font-weight: 700; padding: 3px 9px; border-radius: 999px; margin-bottom: 8px; }
      .t1 { background: rgba(56, 189, 248, 0.16); color: #7DD3FC; border: 1px solid rgba(56, 189, 248, 0.4); }
      .t2 { background: rgba(16, 185, 129, 0.16); color: #6EE7B7; border: 1px solid rgba(16, 185, 129, 0.4); }
      ul { margin-top: 8px; padding-left: 18px; font-size: 12.5px; color: #CBD5E1; line-height: 1.65; }
      .pipe { display: grid; grid-template-columns: repeat(5, 1fr); gap: 10px; margin-top: 12px; }
      .step { background: linear-gradient(160deg, rgba(0, 229, 255, 0.10), rgba(15, 23, 42, 0.92)); border: 1px solid rgba(0, 229, 255, 0.26); border-radius: 12px; padding: 12px; }
      .step-num { font-family: monospace; font-size: 11px; color: #00E5FF; font-weight: 800; }
      .step-title { font-size: 12.5px; font-weight: 700; margin: 4px 0; color: #FFFFFF; }
      .step-desc { font-size: 11.5px; color: #94A3B8; line-height: 1.45; }
      .lat-bar { display: flex; height: 26px; border-radius: 10px; overflow: hidden; margin-top: 12px; border: 1px solid rgba(255,255,255,0.12); }
      .seg { display: flex; align-items: center; justify-content: center; font-family: monospace; font-size: 10.5px; font-weight: 700; color: #04101D; }
      .legend { display: flex; flex-wrap: wrap; gap: 14px; margin-top: 10px; font-size: 11.5px; font-family: monospace; color: #CBD5E1; }
    </style></head><body>
      <div class="wrap">
        <div class="card">
          <div class="kicker">PROBLEM STATEMENT 2 • PRODUCTION METROLOGY ARCHITECTURE</div>
          <h2>Two-Tier Industrial Location &amp; Dimension Verification (&lt; 500 ms Edge GPU Cycle)</h2>
          <p>
            In monocular 2D photography, apparent pixel width scales inversely with camera distance (w_px = f_x · W_mm / Z).
            A fastener 10% closer to the lens projects 10% larger—mathematically indistinguishable from an oversized part.
            Production QA therefore decouples inspection into <b>Tier 1 (Calibrated Planar 2D)</b> and <b>Tier 2 (Full 3D Digital Twin RGB-D)</b>.
          </p>
        </div>
        <div class="tier-grid">
          <div class="tier-box">
            <span class="tier-tag t1">TIER 1 • CALIBRATED 2D PLANAR RIG</span>
            <h3 style="font-size:15px;color:#fff;">Sheet-Metal Panels, PCBs &amp; Flat Covers</h3>
            <ul>
              <li><b>Hardware:</b> Global-shutter RGB + telecentric lens + ChArUco mm/px calibration</li>
              <li><b>Location:</b> Sub-pixel centroid shift (Δx, Δy mm) &amp; in-plane angle Δθ</li>
              <li><b>Dimension:</b> Bidirectional Hausdorff / Chamfer contour distance vs. CAD</li>
              <li><b>Precision / Cost:</b> ±0.08–0.25 mm in-plane • Low BOM ($2K–$5K)</li>
            </ul>
          </div>
          <div class="tier-box">
            <span class="tier-tag t2">TIER 2 • FULL 3D DIGITAL TWIN (PRODUCTION)</span>
            <h3 style="font-size:15px;color:#fff;">3D Castings, Multi-Depth Boxes &amp; Fasteners</h3>
            <ul>
              <li><b>Hardware:</b> Structured-light RGB-D / Laser Profilometer + Polarized LED Dome</li>
              <li><b>Location:</b> FoundationPose + Point-to-Plane ICP → 6DoF (Δx, Δy, Δz, Δr, Δp, Δy)</li>
              <li><b>Dimension:</b> Back-projected point cloud → SDF Point-to-Mesh + RANSAC cylinders</li>
              <li><b>Precision / Cost:</b> ±0.05–0.15 mm full 3D • OPC-UA / MES integrated</li>
            </ul>
          </div>
        </div>
        <div class="card">
          <div class="kicker">5-LAYER EDGE-TO-FACTORY PIPELINE</div>
          <div class="pipe">
            <div class="step"><div class="step-num">LAYER 01</div><div class="step-title">Acquisition</div><div class="step-desc">PLC trigger, cross-polarized LED dome &amp; calibrated RGB-D capture.</div></div>
            <div class="step"><div class="step-num">LAYER 02</div><div class="step-title">Digital Twin</div><div class="step-desc">Native .STEP/.STL mesh, precomputed SDF &amp; GD&amp;T tolerance DB.</div></div>
            <div class="step"><div class="step-num">LAYER 03</div><div class="step-title">6DoF + PS1 Gate</div><div class="step-desc">FoundationPose datum lock + TensorRT DINOv2/SAM2 presence gate.</div></div>
            <div class="step"><div class="step-num">LAYER 04</div><div class="step-title">3D Metrology</div><div class="step-desc">Per-part ICP pose error + SDF deviation heatmap + GD&amp;T verdict.</div></div>
            <div class="step"><div class="step-num">LAYER 05</div><div class="step-title">Factory &amp; MLOps</div><div class="step-desc">OPC-UA PLC reject gate, MES logging &amp; active-learning drift queue.</div></div>
          </div>
        </div>
        <div class="card">
          <div class="kicker">EDGE GPU LATENCY BUDGET (JETSON AGX ORIN / RTX 4000 ADA • TENSORRT FP16)</div>
          <h2>Total Cycle Time: ~410 ms (~2.4 FPS) — Well Under 500 ms Target</h2>
          <div class="lat-bar">
            <div class="seg" style="width:6.1%; background:#38BDF8;">25ms</div>
            <div class="seg" style="width:23.2%; background:#818CF8;">95ms</div>
            <div class="seg" style="width:3.7%; background:#C084FC;">15</div>
            <div class="seg" style="width:34.1%; background:#00E5FF;">140ms</div>
            <div class="seg" style="width:28.0%; background:#34D399;">115ms</div>
            <div class="seg" style="width:4.9%; background:#FBBF24;">20</div>
          </div>
          <div class="legend">
            <span>■ Acquisition (25ms)</span><span>■ 6DoF Datum ICP (95ms)</span><span>■ GPU Raster (15ms)</span>
            <span>■ Batched PS1 AI Gate (140ms)</span><span>■ Per-Part ICP + SDF (115ms)</span><span>■ GD&amp;T + OPC-UA (20ms)</span>
          </div>
        </div>
      </div>
    </body></html>
    """
    components.html(ps2_html, height=740, scrolling=True)


def main() -> None:
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    catalog = discover_reports()

    if not catalog:
        st.error("No precomputed reports found in `outputs/`.")
        return

    with st.sidebar:
        st.markdown(
            """
            <div class="sidebar-brand">
              <div class="sidebar-brand-title">⚡ VIZGUARD AI CLOUD</div>
              <div class="sidebar-brand-sub">Interactive CAD-to-Real Inspection Showcase</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        selected_case = st.selectbox("Assembly Test Case", list(catalog.keys()))
        image_keys = list(catalog[selected_case].keys())
        default_idx = image_keys.index("BG_00_TestImage") if "BG_00_TestImage" in image_keys else 0
        selected_stem = st.selectbox("Inspected Photograph", image_keys, index=default_idx)

        st.markdown("---")
        st.markdown("### Live Decision Thresholds")
        st.caption("Recalculates PASS/FAIL verdicts, KPIs, SVG gauges, and waterfall bands in real time.")
        present_min = st.slider("PRESENT ≥", 0.30, 0.85, 0.56, 0.01)
        absent_max = st.slider("ABSENT ≤", 0.15, 0.70, min(0.42, present_min - 0.02), 0.01)

        st.markdown("---")
        st.markdown(
            """
            <div style="font-family:'JetBrains Mono',monospace;font-size:0.73rem;color:#94A3B8;line-height:1.7;">
              <b>RUNTIME MODE</b><br/>
              Cloud Telemetry Explorer<br/>
              <span style="color:#64748B;">For live local DINOv2 + SAM 2.1 inference, run <code style="color:#00E5FF;">streamlit run app.py</code></span>
            </div>
            """,
            unsafe_allow_html=True,
        )

    entry = catalog[selected_case][selected_stem]
    raw_report = load_json_report(str(entry["json"]))
    report = reclassify_json_report(raw_report, present_min, absent_max)
    summary = report["summary"]
    align = report.get("alignment", {})
    dx, dy = (align.get("shift_px") or [0.0, 0.0])[:2]
    overall_pass = summary["overall_status"] == "PASS"
    inspectable_cnt = summary["inspectable_parts"]
    pass_rate = (summary["PRESENT"] / inspectable_cnt * 100.0) if inspectable_cnt > 0 else 100.0

    # --- Hero Header ---
    st.markdown(
        """
        <div class="hero-shell">
          <div class="hero-flex">
            <div class="hero-brand">
              <svg class="reticle-icon" viewBox="0 0 64 64" fill="none">
                <circle cx="32" cy="32" r="27" stroke="#00E5FF" stroke-width="1.8" stroke-dasharray="10 6" opacity="0.85"/>
                <circle cx="32" cy="32" r="17" stroke="#6366F1" stroke-width="1.5" opacity="0.9"/>
                <circle cx="32" cy="32" r="4" fill="#00E5FF"/>
                <line x1="32" y1="2" x2="32" y2="12" stroke="#00E5FF" stroke-width="2"/>
                <line x1="32" y1="52" x2="32" y2="62" stroke="#00E5FF" stroke-width="2"/>
                <line x1="2" y1="32" x2="12" y2="32" stroke="#00E5FF" stroke-width="2"/>
                <line x1="52" y1="32" x2="62" y2="32" stroke="#00E5FF" stroke-width="2"/>
              </svg>
              <div>
                <div class="hero-kicker">INDUSTRIAL VISUAL QA • DIGITAL TWIN ENGINE</div>
                <h1 class="hero-title">CAD-to-Real Zero-Shot Component Inspector</h1>
                <p class="hero-sub">Cross-domain alignment &amp; multi-signal part presence verification — zero training data, zero golden real dependency.</p>
              </div>
            </div>
            <div class="pill-row">
              <span class="live-pill"><span class="live-dot"></span>CLOUD DEMO LIVE</span>
              <span class="tech-pill">DINOv2 ViT-S/14</span>
              <span class="tech-pill">SAM 2.1</span>
              <span class="tech-pill">SOBEL ECC</span>
            </div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # --- Verdict Ribbon ---
    verdict_cls = "verdict-pass" if overall_pass else "verdict-fail"
    badge_cls = "badge-pass" if overall_pass else "badge-fail"
    verdict_txt = (
        "PASS • ALL VISIBLE PARTS VERIFIED"
        if overall_pass
        else f"FAIL • {summary['ABSENT']} MISSING / {summary['UNCERTAIN']} REVIEW"
    )
    st.markdown(
        f"""
        <div class="verdict-bar {verdict_cls}">
          <div style="display:flex;align-items:center;gap:0.9rem;flex-wrap:wrap;">
            <span class="verdict-badge {badge_cls}">{verdict_txt}</span>
            <span style="font-size:0.86rem;color:#E2E8F0;font-weight:600;">{html.escape(str(report.get('case_name', selected_case)))} / {html.escape(str(report.get('real_image_name', selected_stem)))}</span>
          </div>
          <div class="telemetry-strip">
            <span>ALIGN: <b>{html.escape(str(align.get('method', 'N/A')))}</b></span>
            <span>SHIFT: <b>({dx:+.1f}, {dy:+.1f}) px</b></span>
            <span>SCALE: <b>{float(align.get('scale', 1.0)):.3f}×</b></span>
            <span>EDGE LOCK: <b>{float(align.get('score_after', 0.0)):.3f}</b></span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # --- KPI Strip ---
    st.markdown(
        f"""
        <div class="kpi-grid">
          <div class="kpi-card">
            <div class="kpi-label">Completeness</div>
            <div class="kpi-value {'c-green' if overall_pass else 'c-red'}">{pass_rate:.1f}%</div>
            <div class="kpi-foot">{summary['PRESENT']} of {inspectable_cnt} visible verified</div>
          </div>
          <div class="kpi-card">
            <div class="kpi-label">Inspectable</div>
            <div class="kpi-value c-cyan">{inspectable_cnt}</div>
            <div class="kpi-foot">Out of {summary['total_parts']} BOM parts</div>
          </div>
          <div class="kpi-card">
            <div class="kpi-label">Present</div>
            <div class="kpi-value c-green">{summary['PRESENT']}</div>
            <div class="kpi-foot">Score ≥ {present_min:.2f}</div>
          </div>
          <div class="kpi-card">
            <div class="kpi-label">Absent (Missing)</div>
            <div class="kpi-value {'c-red' if summary['ABSENT'] > 0 else 'c-slate'}">{summary['ABSENT']}</div>
            <div class="kpi-foot">Score ≤ {absent_max:.2f}</div>
          </div>
          <div class="kpi-card">
            <div class="kpi-label">Review Queue</div>
            <div class="kpi-value {'c-amber' if summary['UNCERTAIN'] > 0 else 'c-slate'}">{summary['UNCERTAIN']}</div>
            <div class="kpi-foot">Borderline band</div>
          </div>
          <div class="kpi-card">
            <div class="kpi-label">Occluded Skipped</div>
            <div class="kpi-value c-slate">{summary['OCCLUDED_IN_VIEW']}</div>
            <div class="kpi-foot">0-px / grazing slivers</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # --- Tabs ---
    tab_xray, tab_gauges, tab_waterfall, tab_ps2 = st.tabs([
        "⚡ X-Ray Scanner & Executive Panel",
        "🔬 Per-Part Signal Gauges",
        "📊 Confidence Waterfall & Ledger",
        "🏗️ PS2: 3D Metrology Architecture",
    ])

    with tab_xray:
        if entry["xray_cad"].exists() and entry["xray_real"].exists():
            render_interactive_xray_scanner(
                cad_b64=load_file_b64(str(entry["xray_cad"])),
                real_b64=load_file_b64(str(entry["xray_real"])),
                image_name=f"{selected_case} / {selected_stem}",
                verdict=summary["overall_status"],
            )

        panel_path = entry["panel"]
        if panel_path.exists():
            render_magnifier_viewer(
                panel_b64=load_file_b64(str(panel_path)),
                title=f"{selected_case} / {selected_stem}",
                verdict=summary["overall_status"],
            )
            dl1, dl2 = st.columns(2)
            dl1.download_button(
                "⬇ Download 300-DPI Executive Screenshot (PNG)",
                data=panel_path.read_bytes(),
                file_name=panel_path.name,
                mime="image/png",
                use_container_width=True,
            )
            dl2.download_button(
                "⬇ Download Structured Audit Payload (JSON)",
                data=json.dumps(report, indent=2),
                file_name=f"{selected_stem}_report.json",
                mime="application/json",
                use_container_width=True,
            )

    with tab_gauges:
        inspected = sorted(
            [p for p in report["parts"] if p["status"] != "OCCLUDED_IN_VIEW"],
            key=lambda x: float(x.get("confidence", 0.0)),
        )
        labels = [
            f"{'🔴' if p['status'] == 'ABSENT' else '🟡' if p['status'] == 'UNCERTAIN' else '🟢'} "
            f"ID {int(p['stencil_value']):02d}  |  {p['status']:<9} ({float(p['confidence']):.3f})  —  {p['name']}"
            for p in inspected
        ]
        chosen_idx = st.selectbox("Select Component (Lowest Confidence First)", range(len(inspected)), format_func=lambda i: labels[i])
        part = inspected[chosen_idx]
        render_animated_signal_gauges(part, present_min, absent_max)
        with st.expander("Raw Signal Diagnostics & Geometry Metadata", expanded=True):
            st.json(part)

    with tab_waterfall:
        render_signal_waterfall_chart(report["parts"], present_min, absent_max)
        st.markdown("#### Complete BOM Inspection Ledger")
        rows = [
            {
                "ID": p["stencil_value"],
                "Part Name": p["name"],
                "Tier": p["tier"],
                "Status": p["status"],
                "Fused Score": round(float(p["confidence"]), 3) if p["status"] != "OCCLUDED_IN_VIEW" else None,
                "DINOv2": p.get("scores", {}).get("dinov2"),
                "SAM 2.1": p.get("scores", {}).get("sam2"),
                "Edge": p.get("scores", {}).get("edge"),
                "Clean Pixels": p.get("cleaned_pixels"),
                "Reason": p.get("reason"),
            }
            for p in report["parts"]
        ]
        st.dataframe(rows, use_container_width=True, hide_index=True)

    with tab_ps2:
        render_ps2_architecture_explorer()


if __name__ == "__main__":
    main()