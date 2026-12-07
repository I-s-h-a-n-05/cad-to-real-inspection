"""
VIZGUARD AI — Industrial CAD-to-Real Zero-Shot Inspection Command Center.

Features:
  - Obsidian glassmorphic HUD with animated CAD blueprint backdrop & telemetry cards
  - Interactive HTML5/JS CAD-vs-Real X-Ray Split-Curtain & Auto-Sweep Laser Scanner
  - Animated SVG circular signal gauges + threshold-aware confidence tracks
  - Interactive Multi-Signal Waterfall Chart across all inspectable components
  - Dedicated Problem Statement 2 (3D Digital Twin Metrology) Architecture Explorer

Launch:
    streamlit run app.py
"""

from __future__ import annotations

import base64
import html
import json
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import streamlit as st
import streamlit.components.v1 as components

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.alignment import AlignmentResult, align_cad_to_real
from src.inspector import (
    InspectionReport,
    MultiSignalInspector,
    PartInspectionResult,
    PartStatus,
    reclassify_report,
)
from src.schema import load_case, load_config, load_image_bgr_and_alpha
from src.visualizer import render_executive_3panel, render_part_forensic_strip

st.set_page_config(
    page_title="VIZGUARD AI • CAD-to-Real Inspection Command Center",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Global Cyber-Industrial CSS & Animations
# ---------------------------------------------------------------------------
CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;600;700&display=swap');

:root {
    --bg-deep: #060A14;
    --bg-card: rgba(13, 21, 38, 0.72);
    --border-subtle: rgba(148, 163, 184, 0.16);
    --border-glow: rgba(0, 229, 255, 0.35);
    --cyan: #00E5FF;
    --emerald: #10B981;
    --crimson: #F43F5E;
    --amber: #F59E0B;
    --slate: #94A3B8;
    --text-main: #E6EEF8;
}

/* Main canvas with subtle animated CAD blueprint grid */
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

/* Clean top padding & hide default Streamlit chrome */
header[data-testid="stHeader"] {
    background: rgba(6, 10, 20, 0.65);
    backdrop-filter: blur(10px);
}
.block-container {
    padding-top: 1.5rem;
    padding-bottom: 3rem;
    max-width: 1520px;
}

/* Sidebar Glassmorphism */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, rgba(10, 17, 32, 0.96) 0%, rgba(6, 10, 20, 0.98) 100%);
    border-right: 1px solid rgba(0, 229, 255, 0.16);
}
section[data-testid="stSidebar"] .stButton > button[kind="primary"] {
    background: linear-gradient(135deg, #00C6FF 0%, #0072FF 100%);
    border: 1px solid rgba(0, 229, 255, 0.5);
    color: #FFFFFF;
    font-weight: 700;
    letter-spacing: 0.04em;
    border-radius: 10px;
    padding: 0.65rem 1rem;
    box-shadow: 0 0 22px rgba(0, 229, 255, 0.28);
    transition: all 0.25s cubic-bezier(0.22, 1, 0.36, 1);
}
section[data-testid="stSidebar"] .stButton > button[kind="primary"]:hover {
    transform: translateY(-2px);
    box-shadow: 0 0 32px rgba(0, 229, 255, 0.55);
}

/* Animations */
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

/* Hero Command Banner */
.hero-shell {
    position: relative;
    border-radius: 18px;
    padding: 1.5rem 1.85rem;
    margin-bottom: 1.25rem;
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
.hero-flex {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 1.25rem;
    flex-wrap: wrap;
}
.hero-brand {
    display: flex;
    align-items: center;
    gap: 1rem;
}
.reticle-icon {
    width: 52px;
    height: 52px;
    flex-shrink: 0;
    animation: spinSlow 24s linear infinite;
}
.hero-kicker {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.16em;
    color: var(--cyan);
    text-transform: uppercase;
    margin-bottom: 0.25rem;
}
.hero-title {
    font-size: 1.75rem;
    font-weight: 800;
    letter-spacing: -0.02em;
    margin: 0;
    background: linear-gradient(90deg, #FFFFFF 0%, #BAE6FD 55%, #00E5FF 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}
.hero-sub {
    font-size: 0.88rem;
    color: #94A3B8;
    margin: 0.25rem 0 0 0;
}
.pill-row {
    display: flex;
    align-items: center;
    gap: 0.5rem;
    flex-wrap: wrap;
}
.tech-pill {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem;
    font-weight: 600;
    padding: 0.32rem 0.7rem;
    border-radius: 999px;
    background: rgba(15, 23, 42, 0.85);
    border: 1px solid rgba(0, 229, 255, 0.25);
    color: #CFFAFE;
}
.live-pill {
    display: inline-flex;
    align-items: center;
    gap: 0.45rem;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem;
    font-weight: 700;
    padding: 0.32rem 0.8rem;
    border-radius: 999px;
    background: rgba(16, 185, 129, 0.12);
    border: 1px solid rgba(16, 185, 129, 0.45);
    color: #6EE7B7;
}
.live-dot {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: #10B981;
    animation: pulseBeacon 2s infinite;
}

/* Verdict Ribbon */
.verdict-bar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 1rem;
    padding: 0.9rem 1.35rem;
    border-radius: 14px;
    margin-bottom: 1.15rem;
    animation: fadeSlideUp 0.6s ease-out;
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
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.9rem;
    font-weight: 800;
    letter-spacing: 0.08em;
    padding: 0.32rem 0.85rem;
    border-radius: 8px;
}
.badge-pass { background: #10B981; color: #022C22; }
.badge-fail { background: #F43F5E; color: #FFF1F2; }
.telemetry-strip {
    display: flex;
    gap: 1.2rem;
    flex-wrap: wrap;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.78rem;
    color: #CBD5E1;
}
.telemetry-strip b { color: #00E5FF; }

/* HUD KPI Grid */
.kpi-grid {
    display: grid;
    grid-template-columns: repeat(6, minmax(0, 1fr));
    gap: 0.85rem;
    margin-bottom: 1.35rem;
}
@media (max-width: 1100px) {
    .kpi-grid { grid-template-columns: repeat(3, minmax(0, 1fr)); }
}
.kpi-card {
    position: relative;
    background: var(--bg-card);
    border: 1px solid var(--border-subtle);
    border-radius: 14px;
    padding: 1rem 1.1rem;
    backdrop-filter: blur(14px);
    transition: transform 0.22s ease, border-color 0.22s ease, box-shadow 0.22s ease;
    animation: fadeSlideUp 0.65s ease-out;
}
.kpi-card:hover {
    transform: translateY(-4px);
    border-color: var(--border-glow);
    box-shadow: 0 12px 30px rgba(0, 229, 255, 0.12);
}
.kpi-label {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.68rem;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: #94A3B8;
    margin-bottom: 0.35rem;
}
.kpi-value {
    font-size: 1.95rem;
    font-weight: 800;
    line-height: 1.05;
    font-family: 'JetBrains Mono', monospace;
}
.kpi-foot {
    font-size: 0.73rem;
    color: #64748B;
    margin-top: 0.35rem;
}
.c-cyan { color: #00E5FF; }
.c-green { color: #34D399; }
.c-red { color: #FB7185; }
.c-amber { color: #FBBF24; }
.c-slate { color: #94A3B8; }

/* Upgraded Tabs */
.stTabs [data-baseweb="tab-list"] {
    gap: 0.5rem;
    background: rgba(13, 21, 38, 0.7);
    padding: 0.4rem;
    border-radius: 14px;
    border: 1px solid rgba(148, 163, 184, 0.14);
}
.stTabs [data-baseweb="tab"] {
    border-radius: 10px;
    padding: 0.6rem 1.15rem;
    color: #94A3B8;
    font-weight: 600;
    font-size: 0.88rem;
    transition: all 0.2s ease;
}
.stTabs [aria-selected="true"] {
    background: linear-gradient(135deg, rgba(0, 229, 255, 0.18), rgba(99, 102, 241, 0.2)) !important;
    color: #FFFFFF !important;
    border: 1px solid rgba(0, 229, 255, 0.38) !important;
    box-shadow: 0 0 18px rgba(0, 229, 255, 0.16);
}

/* Glass Container */
.glass-panel {
    background: var(--bg-card);
    border: 1px solid var(--border-subtle);
    border-radius: 16px;
    padding: 1.25rem;
    backdrop-filter: blur(14px);
    margin-bottom: 1rem;
}

/* Sidebar Brand Card */
.sidebar-brand {
    padding: 0.9rem 1rem;
    border-radius: 12px;
    background: linear-gradient(135deg, rgba(0, 229, 255, 0.12), rgba(99, 102, 241, 0.12));
    border: 1px solid rgba(0, 229, 255, 0.25);
    margin-bottom: 1rem;
}
.sidebar-brand-title {
    font-family: 'JetBrains Mono', monospace;
    font-weight: 800;
    font-size: 0.92rem;
    color: #E0F2FE;
    letter-spacing: 0.06em;
}
.sidebar-brand-sub {
    font-size: 0.74rem;
    color: #94A3B8;
    margin-top: 0.2rem;
}

/* Download buttons */
.stDownloadButton > button {
    background: rgba(15, 23, 42, 0.85);
    border: 1px solid rgba(0, 229, 255, 0.3);
    color: #E0F2FE;
    font-weight: 600;
    border-radius: 10px;
    transition: all 0.2s ease;
}
.stDownloadButton > button:hover {
    border-color: #00E5FF;
    background: rgba(0, 229, 255, 0.14);
    transform: translateY(-1px);
}
</style>
"""


# ---------------------------------------------------------------------------
# Cached Model & Helper Utilities
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Initializing DINOv2 ViT-S/14 + SAM 2.1 Zero-Shot Engine...")
def get_inspector(config_path: str) -> tuple[dict[str, Any], MultiSignalInspector]:
    cfg = load_config(Path(config_path))
    return cfg, MultiSignalInspector(cfg)


def _discover_cases(root: Path) -> list[Path]:
    found: list[Path] = []
    if (root / "FG_00.png").exists() and (root / "Mask_00_00.bmp").exists():
        found.append(root)
    if root.exists():
        for child in sorted(root.iterdir()):
            if child.is_dir() and (child / "FG_00.png").exists() and (child / "Mask_00_00.bmp").exists():
                found.append(child)
    return found


def _encode_bgr_to_b64_jpeg(bgr: np.ndarray, max_width: int = 1200, quality: int = 88) -> str:
    h, w = bgr.shape[:2]
    if w > max_width:
        scale = max_width / float(w)
        bgr = cv2.resize(bgr, (max_width, int(round(h * scale))), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        return ""
    return base64.b64encode(buf.tobytes()).decode("ascii")


def _build_xray_canvases(
    real_bgr: np.ndarray,
    alignment: AlignmentResult,
    report: InspectionReport,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Build two tightly-cropped, pixel-aligned canvases for the interactive X-Ray Scanner:
      1. CAD Blueprint canvas (dark slate backdrop + glowing cyan/emerald/red CAD contours)
      2. Real Inspection Overlay canvas (green fill for PRESENT, red hatched for ABSENT, amber for UNCERTAIN)
    """
    mask = alignment.warped_mask
    ys, xs = np.where(mask > 0)
    h, w = real_bgr.shape[:2]
    if ys.size > 0:
        pad = int(max(h, w) * 0.045)
        x0 = max(0, int(xs.min()) - pad)
        y0 = max(0, int(ys.min()) - pad)
        x1 = min(w, int(xs.max()) + pad)
        y1 = min(h, int(ys.max()) + pad)
    else:
        x0, y0, x1, y1 = 0, 0, w, h

    cad_crop = alignment.warped_fg_bgr[y0:y1, x0:x1].copy()
    real_crop = real_bgr[y0:y1, x0:x1].copy()
    mask_crop = mask[y0:y1, x0:x1]

    # Blueprint styling on CAD background (replace pure black background with dark blueprint tone)
    bg_region = mask_crop == 0
    cad_canvas = cad_crop.copy()
    cad_canvas[bg_region] = (28, 18, 12)  # BGR dark navy

    real_overlay = real_crop.copy()
    ch, cw = real_overlay.shape[:2]

    # Precompute diagonal red hatch mask for missing components
    yy, xx = np.indices((ch, cw))
    hatch = (((xx + yy) // 14) % 2 == 0)

    for p in report.parts:
        if p.status == PartStatus.OCCLUDED_IN_VIEW:
            continue
        pm = (mask_crop == p.stencil_value).astype(np.uint8)
        if not np.any(pm):
            continue
        contours, _ = cv2.findContours(pm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        if p.status == PartStatus.PRESENT:
            color = (129, 185, 16)  # Emerald BGR
            cv2.drawContours(cad_canvas, contours, -1, (255, 229, 0), 3)  # Cyan CAD outline
            overlay_fill = real_overlay.copy()
            overlay_fill[pm > 0] = color
            real_overlay = cv2.addWeighted(overlay_fill, 0.22, real_overlay, 0.78, 0)
            cv2.drawContours(real_overlay, contours, -1, (153, 211, 52), 4)
        elif p.status == PartStatus.ABSENT:
            color = (94, 63, 244)  # Crimson BGR
            cv2.drawContours(cad_canvas, contours, -1, color, 5)
            hatch_region = (pm > 0) & hatch
            solid_region = (pm > 0) & (~hatch)
            overlay_fill = real_overlay.copy()
            overlay_fill[hatch_region] = (80, 50, 255)
            overlay_fill[solid_region] = (40, 25, 160)
            real_overlay = cv2.addWeighted(overlay_fill, 0.45, real_overlay, 0.55, 0)
            cv2.drawContours(real_overlay, contours, -1, (110, 85, 255), 6)
            # Callout badge
            py, px = np.where(pm > 0)
            cx, cy = int(px.mean()), int(py.mean())
            label = f"MISSING ID:{p.stencil_value}"
            cv2.rectangle(real_overlay, (max(4, cx - 105), max(4, cy - 26)), (min(cw - 4, cx + 105), min(ch - 4, cy + 16)), (20, 16, 48), -1)
            cv2.rectangle(real_overlay, (max(4, cx - 105), max(4, cy - 26)), (min(cw - 4, cx + 105), min(ch - 4, cy + 16)), (94, 63, 244), 2)
            cv2.putText(real_overlay, label, (max(10, cx - 94), max(22, cy + 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 240, 245), 2, cv2.LINE_AA)
        else:
            color = (11, 158, 245)  # Amber BGR
            cv2.drawContours(cad_canvas, contours, -1, color, 4)
            overlay_fill = real_overlay.copy()
            overlay_fill[pm > 0] = color
            real_overlay = cv2.addWeighted(overlay_fill, 0.30, real_overlay, 0.70, 0)
            cv2.drawContours(real_overlay, contours, -1, (36, 191, 251), 5)

    return cad_canvas, real_overlay


# ---------------------------------------------------------------------------
# Interactive HTML5/JS Components
# ---------------------------------------------------------------------------
def render_interactive_xray_scanner(cad_b64: str, real_b64: str, image_name: str, verdict: str) -> None:
    """Renders an interactive 60-FPS split-curtain + auto-sweep laser scanner + X-Ray opacity mixer."""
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
        display: flex;
        align-items: center;
        justify-content: space-between;
        flex-wrap: wrap;
        gap: 10px;
        margin-bottom: 12px;
        padding-bottom: 10px;
        border-bottom: 1px solid rgba(148, 163, 184, 0.16);
      }
      .tb-left { display: flex; align-items: center; gap: 10px; }
      .tb-title { font-family: monospace; font-size: 13px; font-weight: 700; color: #00E5FF; letter-spacing: 0.08em; }
      .tb-sub { font-size: 12px; color: #94A3B8; }
      .controls { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }
      .btn {
        cursor: pointer;
        border: 1px solid rgba(0, 229, 255, 0.4);
        background: rgba(0, 229, 255, 0.12);
        color: #E0F2FE;
        font-size: 12px;
        font-weight: 600;
        padding: 6px 12px;
        border-radius: 8px;
        transition: all 0.2s ease;
      }
      .btn:hover { background: rgba(0, 229, 255, 0.24); box-shadow: 0 0 14px rgba(0, 229, 255, 0.35); }
      .btn.active { background: #00E5FF; color: #04101D; font-weight: 800; box-shadow: 0 0 18px rgba(0, 229, 255, 0.65); }
      .slider-wrap { display: flex; align-items: center; gap: 7px; font-size: 11px; font-family: monospace; color: #CBD5E1; }
      input[type=range] { accent-color: #00E5FF; width: 105px; cursor: pointer; }

      .stage {
        position: relative;
        width: 100%;
        height: 490px;
        border-radius: 12px;
        overflow: hidden;
        background: #040710;
        border: 1px solid rgba(0, 229, 255, 0.2);
        user-select: none;
        cursor: ew-resize;
      }
      .stage img {
        position: absolute;
        inset: 0;
        width: 100%;
        height: 100%;
        object-fit: contain;
        pointer-events: none;
      }
      .cad-layer {
        position: absolute;
        inset: 0;
        clip-path: inset(0 50% 0 0);
      }
      .laser-line {
        position: absolute;
        top: 0; bottom: 0;
        left: 50%;
        width: 2px;
        background: #00E5FF;
        box-shadow: 0 0 12px #00E5FF, 0 0 28px rgba(0, 229, 255, 0.9);
        pointer-events: none;
        transform: translateX(-1px);
      }
      .laser-handle {
        position: absolute;
        top: 50%;
        left: 50%;
        transform: translate(-50%, -50%);
        width: 40px;
        height: 40px;
        border-radius: 50%;
        background: rgba(6, 10, 20, 0.88);
        border: 2px solid #00E5FF;
        box-shadow: 0 0 18px rgba(0, 229, 255, 0.7);
        display: flex;
        align-items: center;
        justify-content: center;
        color: #00E5FF;
        font-weight: 800;
        font-size: 14px;
        pointer-events: none;
      }
      .corner-tag {
        position: absolute;
        top: 12px;
        padding: 5px 11px;
        border-radius: 8px;
        font-family: monospace;
        font-size: 11px;
        font-weight: 700;
        letter-spacing: 0.08em;
        backdrop-filter: blur(8px);
        pointer-events: none;
      }
      .tag-left { left: 12px; background: rgba(0, 229, 255, 0.16); border: 1px solid rgba(0, 229, 255, 0.45); color: #CFFAFE; }
      .tag-right { right: 12px; background: rgba(16, 185, 129, 0.18); border: 1px solid rgba(16, 185, 129, 0.45); color: #D1FAE5; }
      .hud-footer {
        position: absolute;
        bottom: 10px;
        left: 50%;
        transform: translateX(-50%);
        background: rgba(6, 10, 20, 0.78);
        border: 1px solid rgba(148, 163, 184, 0.25);
        border-radius: 999px;
        padding: 4px 14px;
        font-family: monospace;
        font-size: 11px;
        color: #CBD5E1;
        pointer-events: none;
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
            <button id="sweepBtn" class="btn active">▶ AUTO LASER SCAN</button>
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

        let pct = 50;
        let sweeping = true;
        let dir = 0.42;
        let dragging = false;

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
        sweepBtn.textContent = '❚❚ PAUSE LASER SCAN';

        centerBtn.addEventListener('click', () => {
          sweeping = false;
          sweepBtn.classList.remove('active');
          sweepBtn.textContent = '▶ AUTO LASER SCAN';
          setSplit(50);
        });

        opacitySlider.addEventListener('input', () => {
          const v = opacitySlider.value;
          cadImg.style.opacity = (v / 100).toString();
          opVal.textContent = `${v}%`;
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


def render_animated_signal_gauges(
    part: PartInspectionResult,
    present_min: float,
    absent_max: float,
) -> None:
    """Renders 4 animated glowing SVG circular telemetry gauges for a selected component."""
    d_val = float(part.score_dinov2 or 0.0)
    s_val = float(part.score_sam2 or 0.0)
    e_val = float(part.score_edge or 0.0)
    f_val = float(part.confidence)

    status_color = (
        "#10B981" if part.status == PartStatus.PRESENT
        else "#F43F5E" if part.status == PartStatus.ABSENT
        else "#F59E0B"
    )

    def _gauge_svg(title: str, subtitle: str, val: float, color: str) -> str:
        val_clamped = max(0.0, min(1.0, val))
        circ = 2 * 3.14159 * 42
        offset = circ * (1.0 - val_clamped)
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
    <html>
    <head>
    <style>
      * {{ box-sizing: border-box; margin: 0; padding: 0; font-family: 'Inter', system-ui, sans-serif; }}
      body {{ background: transparent; color: #E6EEF8; }}
      .grid {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin-bottom: 14px; }}
      .g-card {{
        background: rgba(13, 21, 38, 0.85);
        border: 1px solid rgba(148, 163, 184, 0.18);
        border-radius: 14px;
        padding: 14px 10px;
        text-align: center;
      }}
      .g-svg {{ width: 98px; height: 98px; }}
      .g-track {{ fill: none; stroke: rgba(148, 163, 184, 0.14); stroke-width: 8; }}
      .g-fill {{
        fill: none; stroke-width: 8; stroke-linecap: round;
        transform: rotate(-90deg); transform-origin: 50% 50%;
        transition: stroke-dashoffset 0.8s cubic-bezier(0.22, 1, 0.36, 1);
      }}
      .g-num {{ fill: #FFFFFF; font-family: monospace; font-size: 16px; font-weight: 800; }}
      .g-pct {{ fill: #94A3B8; font-family: monospace; font-size: 10px; }}
      .g-title {{ font-size: 12px; font-weight: 700; margin-top: 4px; color: #E2E8F0; }}
      .g-sub {{ font-size: 10px; color: #94A3B8; margin-top: 2px; font-family: monospace; }}

      .track-box {{
        background: rgba(13, 21, 38, 0.85);
        border: 1px solid rgba(148, 163, 184, 0.18);
        border-radius: 12px;
        padding: 12px 16px;
      }}
      .track-head {{ display: flex; justify-content: space-between; font-size: 11px; font-family: monospace; margin-bottom: 8px; color: #CBD5E1; }}
      .bar-bg {{ position: relative; height: 14px; border-radius: 999px; background: linear-gradient(90deg, rgba(244,63,94,0.35) 0%, rgba(245,158,11,0.35) 50%, rgba(16,185,129,0.35) 100%); }}
      .marker {{ position: absolute; top: -4px; bottom: -4px; width: 2px; }}
      .m-abs {{ left: {absent_max*100:.1f}%; background: #F43F5E; }}
      .m-pres {{ left: {present_min*100:.1f}%; background: #10B981; }}
      .dot-score {{
        position: absolute; top: 50%; left: {max(1.0, min(99.0, f_val*100)):.1f}%;
        transform: translate(-50%, -50%);
        width: 18px; height: 18px; border-radius: 50%;
        background: {status_color}; border: 2px solid #FFFFFF;
        box-shadow: 0 0 14px {status_color};
      }}
    </style>
    </head>
    <body>
      <div class="grid">
        {_gauge_svg("FUSED ENSEMBLE", part.status.value, f_val, status_color)}
        {_gauge_svg("DINOV2 SEMANTIC", "ViT-S/14 Dense Patch", d_val, "#00E5FF")}
        {_gauge_svg("SAM 2.1 GEOMETRY", "Prompted IoU + BF1", s_val, "#818CF8")}
        {_gauge_svg("DIRECTIONAL EDGE", "CLAHE Sobel Match", e_val, "#38BDF8")}
      </div>
      <div class="track-box">
        <div class="track-head">
          <span>DECISION SPECTRUM (0.00 → 1.00)</span>
          <span>ABSENT ≤ {absent_max:.2f} &nbsp;|&nbsp; PRESENT ≥ {present_min:.2f}</span>
        </div>
        <div class="bar-bg">
          <div class="marker m-abs"></div>
          <div class="marker m-pres"></div>
          <div class="dot-score"></div>
        </div>
      </div>
    </body>
    </html>
    """
    components.html(gauges_html, height=238, scrolling=False)


def render_signal_waterfall_chart(
    parts: list[PartInspectionResult],
    present_min: float,
    absent_max: float,
) -> None:
    """Interactive HTML5/CSS horizontal confidence waterfall across all inspectable parts."""
    inspectable = sorted(
        [p for p in parts if p.status != PartStatus.OCCLUDED_IN_VIEW],
        key=lambda x: x.confidence,
    )
    rows_html = []
    for p in inspectable:
        c = (
            "#10B981" if p.status == PartStatus.PRESENT
            else "#F43F5E" if p.status == PartStatus.ABSENT
            else "#F59E0B"
        )
        d = p.score_dinov2 or 0.0
        s = p.score_sam2 or 0.0
        e = p.score_edge or 0.0
        short_name = html.escape(p.name[:34] + ("…" if len(p.name) > 34 else ""))
        rows_html.append(
            f"""
            <div class="wf-row" title="ID {p.stencil_value} {html.escape(p.name)} | Fused={p.confidence:.3f} | DINO={d:.2f}, SAM={s:.2f}, Edge={e:.2f}">
              <div class="wf-id">ID {p.stencil_value:02d}</div>
              <div class="wf-name">{short_name}</div>
              <div class="wf-bar-wrap">
                <div class="wf-line abs" style="left:{absent_max*100:.1f}%"></div>
                <div class="wf-line pres" style="left:{present_min*100:.1f}%"></div>
                <div class="wf-bar" style="width:{max(2.0, p.confidence*100):.1f}%; background:linear-gradient(90deg, {c}88, {c}); box-shadow:0 0 12px {c}55;"></div>
              </div>
              <div class="wf-score" style="color:{c}">{p.confidence:.3f}</div>
              <div class="wf-sigs">D:{d:.2f} · S:{s:.2f} · E:{e:.2f}</div>
            </div>
            """
        )

    height = max(260, 75 + len(inspectable) * 34)
    chart_html = f"""
    <!DOCTYPE html>
    <html>
    <head>
    <style>
      * {{ box-sizing: border-box; margin: 0; padding: 0; font-family: 'Inter', system-ui, sans-serif; }}
      body {{ background: transparent; color: #E6EEF8; }}
      .wf-shell {{
        background: rgba(13, 21, 38, 0.85);
        border: 1px solid rgba(148, 163, 184, 0.18);
        border-radius: 14px;
        padding: 16px;
      }}
      .wf-head {{
        display: flex; justify-content: space-between; align-items: center;
        margin-bottom: 12px; font-family: monospace; font-size: 12px; color: #94A3B8;
      }}
      .wf-head b {{ color: #00E5FF; }}
      .wf-row {{
        display: grid;
        grid-template-columns: 52px 230px 1fr 56px 155px;
        align-items: center;
        gap: 10px;
        padding: 6px 8px;
        border-radius: 8px;
        transition: background 0.15s ease;
      }}
      .wf-row:hover {{ background: rgba(0, 229, 255, 0.08); }}
      .wf-id {{ font-family: monospace; font-size: 11px; font-weight: 700; color: #00E5FF; }}
      .wf-name {{ font-size: 12px; color: #E2E8F0; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}
      .wf-bar-wrap {{ position: relative; height: 14px; background: rgba(15, 23, 42, 0.9); border-radius: 999px; overflow: hidden; }}
      .wf-bar {{ height: 100%; border-radius: 999px; transition: width 0.6s ease; }}
      .wf-line {{ position: absolute; top: 0; bottom: 0; width: 1.5px; z-index: 2; opacity: 0.85; }}
      .wf-line.abs {{ background: #F43F5E; }}
      .wf-line.pres {{ background: #10B981; }}
      .wf-score {{ font-family: monospace; font-size: 12px; font-weight: 800; text-align: right; }}
      .wf-sigs {{ font-family: monospace; font-size: 11px; color: #94A3B8; text-align: right; }}
    </style>
    </head>
    <body>
      <div class="wf-shell">
        <div class="wf-head">
          <span><b>MULTI-SIGNAL CONFIDENCE WATERFALL</b> (Lowest → Highest)</span>
          <span><span style="color:#F43F5E;">│</span> ABSENT ≤ {absent_max:.2f} &nbsp;&nbsp; <span style="color:#10B981;">│</span> PRESENT ≥ {present_min:.2f}</span>
        </div>
        {''.join(rows_html)}
      </div>
    </body>
    </html>
    """
    components.html(chart_html, height=height, scrolling=True)


def render_ps2_architecture_explorer() -> None:
    """Interactive Problem Statement 2 showcase embedded directly in the command center."""
    ps2_html = """
    <!DOCTYPE html>
    <html>
    <head>
    <style>
      * { box-sizing: border-box; margin: 0; padding: 0; font-family: 'Inter', system-ui, sans-serif; }
      body { background: transparent; color: #E6EEF8; }
      .wrap { display: flex; flex-direction: column; gap: 16px; }
      .card {
        background: rgba(13, 21, 38, 0.88);
        border: 1px solid rgba(0, 229, 255, 0.22);
        border-radius: 16px;
        padding: 18px 20px;
      }
      .kicker { font-family: monospace; font-size: 11px; color: #00E5FF; letter-spacing: 0.14em; font-weight: 700; margin-bottom: 6px; }
      h2 { font-size: 18px; margin-bottom: 8px; color: #FFFFFF; }
      p { font-size: 13px; color: #CBD5E1; line-height: 1.55; }
      .tier-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 14px; }
      .tier-box {
        background: rgba(8, 13, 27, 0.85);
        border: 1px solid rgba(148, 163, 184, 0.2);
        border-radius: 14px;
        padding: 16px;
        transition: transform 0.2s ease, border-color 0.2s ease;
      }
      .tier-box:hover { transform: translateY(-3px); border-color: #00E5FF; }
      .tier-tag { display: inline-block; font-family: monospace; font-size: 11px; font-weight: 700; padding: 3px 9px; border-radius: 999px; margin-bottom: 8px; }
      .t1 { background: rgba(56, 189, 248, 0.16); color: #7DD3FC; border: 1px solid rgba(56, 189, 248, 0.4); }
      .t2 { background: rgba(16, 185, 129, 0.16); color: #6EE7B7; border: 1px solid rgba(16, 185, 129, 0.4); }
      ul { margin-top: 8px; padding-left: 18px; font-size: 12.5px; color: #CBD5E1; line-height: 1.65; }

      .pipe { display: grid; grid-template-columns: repeat(5, 1fr); gap: 10px; margin-top: 12px; }
      .step {
        background: linear-gradient(160deg, rgba(0, 229, 255, 0.10), rgba(15, 23, 42, 0.92));
        border: 1px solid rgba(0, 229, 255, 0.26);
        border-radius: 12px;
        padding: 12px;
      }
      .step-num { font-family: monospace; font-size: 11px; color: #00E5FF; font-weight: 800; }
      .step-title { font-size: 12.5px; font-weight: 700; margin: 4px 0; color: #FFFFFF; }
      .step-desc { font-size: 11.5px; color: #94A3B8; line-height: 1.45; }

      .lat-bar { display: flex; height: 26px; border-radius: 10px; overflow: hidden; margin-top: 12px; border: 1px solid rgba(255,255,255,0.12); }
      .seg { display: flex; align-items: center; justify-content: center; font-family: monospace; font-size: 10.5px; font-weight: 700; color: #04101D; }
      .legend { display: flex; flex-wrap: wrap; gap: 14px; margin-top: 10px; font-size: 11.5px; font-family: monospace; color: #CBD5E1; }
    </style>
    </head>
    <body>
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
            <span>■ Acquisition (25ms)</span>
            <span>■ 6DoF Datum ICP (95ms)</span>
            <span>■ GPU Raster (15ms)</span>
            <span>■ Batched PS1 AI Gate (140ms)</span>
            <span>■ Per-Part ICP + SDF (115ms)</span>
            <span>■ GD&amp;T + OPC-UA (20ms)</span>
          </div>
        </div>
      </div>
    </body>
    </html>
    """
    components.html(ps2_html, height=740, scrolling=True)


# ---------------------------------------------------------------------------
# Main Command Center Application
# ---------------------------------------------------------------------------
def main() -> None:
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    cfg_path = REPO_ROOT / "configs" / "default.yaml"
    cfg, inspector = get_inspector(str(cfg_path))

    # --- Sidebar Controls ---
    with st.sidebar:
        st.markdown(
            """
            <div class="sidebar-brand">
              <div class="sidebar-brand-title">⚡ VIZGUARD AI ENGINE</div>
              <div class="sidebar-brand-sub">Zero-Shot CAD-to-Real QA Console v1.0</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("### Dataset & Target")
        root_input = st.text_input("Dataset Root Directory", value=str(REPO_ROOT))
        cases = _discover_cases(Path(root_input))

        if not cases:
            st.error("No valid CAD inspection cases (`FG_00.png` + `Mask_00_00.bmp`) found.")
            return

        case_map = {c.name: c for c in cases}
        selected_case_name = st.selectbox("Assembly Test Case", list(case_map.keys()))
        selected_case_dir = case_map[selected_case_name]
        case = load_case(selected_case_dir, cfg)

        real_names = [p.name for p in case.real_paths]
        default_idx = real_names.index("BG_00_TestImage.png") if "BG_00_TestImage.png" in real_names else 0
        selected_real_name = st.selectbox("Real Inspection Photograph", real_names, index=default_idx)
        selected_real_path = selected_case_dir / selected_real_name

        run_btn = st.button("⚡ RUN ZERO-SHOT INSPECTION", type="primary", use_container_width=True)

        st.markdown("---")
        st.markdown("### Live Decision Thresholds")
        st.caption("Adjusts verdicts, X-Ray overlays & KPIs instantly without re-running models.")
        default_pres = float(cfg.get("detector", {}).get("thresholds", {}).get("present_min", 0.56))
        default_abs = float(cfg.get("detector", {}).get("thresholds", {}).get("absent_max", 0.42))
        present_min = st.slider("PRESENT ≥", 0.30, 0.85, default_pres, 0.01)
        absent_max = st.slider("ABSENT ≤", 0.15, 0.70, min(default_abs, present_min - 0.02), 0.01)

        st.markdown("---")
        st.markdown(
            f"""
            <div style="font-family:'JetBrains Mono',monospace;font-size:0.73rem;color:#94A3B8;line-height:1.7;">
              <b>CASE CONTRACT</b><br/>
              JSON Key: <span style="color:#00E5FF;">{html.escape(case.json_top_key)}</span><br/>
              Stencil Plane: <span style="color:#34D399;">Channel {case.stencil_channel_name} (Lossless)</span><br/>
              Catalog Parts: <span style="color:#E2E8F0;">{len(case.parts)}</span><br/>
              Resolution: <span style="color:#E2E8F0;">{case.image_width}×{case.image_height}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # --- Hero Command Header ---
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
              <span class="live-pill"><span class="live-dot"></span>ENGINE READY</span>
              <span class="tech-pill">DINOv2 ViT-S/14</span>
              <span class="tech-pill">SAM 2.1</span>
              <span class="tech-pill">SOBEL ECC</span>
            </div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # --- Run / Cache Inference ---
    cache_key = f"{selected_case_dir}::{selected_real_name}"
    if run_btn or st.session_state.get("last_key") != cache_key:
        with st.spinner(f"Aligning CAD blueprint & running 3-signal zero-shot ensemble on {selected_real_name}..."):
            t0 = time.perf_counter()
            real_bgr, _ = load_image_bgr_and_alpha(selected_real_path)
            alignment = align_cad_to_real(case, real_bgr, cfg)
            raw_report = inspector.inspect(
                case=case,
                real_bgr=real_bgr,
                alignment=alignment,
                real_image_name=selected_real_name,
                keep_debug_artifacts=True,
            )
            elapsed = time.perf_counter() - t0
            st.session_state["last_key"] = cache_key
            st.session_state["real_bgr"] = real_bgr
            st.session_state["alignment"] = alignment
            st.session_state["raw_report"] = raw_report
            st.session_state["elapsed"] = elapsed

    real_bgr: np.ndarray = st.session_state["real_bgr"]
    alignment: AlignmentResult = st.session_state["alignment"]
    report: InspectionReport = reclassify_report(st.session_state["raw_report"], present_min, absent_max)
    elapsed: float = st.session_state["elapsed"]
    c = report.counts
    inspectable_cnt = len(report.parts) - c["OCCLUDED_IN_VIEW"]
    pass_rate = (c["PRESENT"] / inspectable_cnt * 100.0) if inspectable_cnt > 0 else 100.0

    # --- Animated Verdict & Alignment Telemetry Ribbon ---
    verdict_cls = "verdict-pass" if report.overall_pass else "verdict-fail"
    badge_cls = "badge-pass" if report.overall_pass else "badge-fail"
    verdict_txt = "PASS • ALL VISIBLE PARTS VERIFIED" if report.overall_pass else f"FAIL • {c['ABSENT']} MISSING / {c['UNCERTAIN']} REVIEW"
    dx, dy = report.alignment_shift_px

    st.markdown(
        f"""
        <div class="verdict-bar {verdict_cls}">
          <div style="display:flex;align-items:center;gap:0.9rem;flex-wrap:wrap;">
            <span class="verdict-badge {badge_cls}">{verdict_txt}</span>
            <span style="font-size:0.86rem;color:#E2E8F0;font-weight:600;">{html.escape(report.case_name)} / {html.escape(report.real_image_name)}</span>
          </div>
          <div class="telemetry-strip">
            <span>ALIGN: <b>{html.escape(report.alignment_method)}</b></span>
            <span>SHIFT: <b>({dx:+.1f}, {dy:+.1f}) px</b></span>
            <span>SCALE: <b>{report.alignment_scale:.3f}×</b></span>
            <span>EDGE LOCK: <b>{report.alignment_score_after:.3f}</b></span>
            <span>CYCLE: <b>{elapsed:.1f}s</b></span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # --- 6-Tile Glassmorphic HUD KPI Strip ---
    st.markdown(
        f"""
        <div class="kpi-grid">
          <div class="kpi-card">
            <div class="kpi-label">Completeness</div>
            <div class="kpi-value {'c-green' if report.overall_pass else 'c-red'}">{pass_rate:.1f}%</div>
            <div class="kpi-foot">{c['PRESENT']} of {inspectable_cnt} visible verified</div>
          </div>
          <div class="kpi-card">
            <div class="kpi-label">Inspectable</div>
            <div class="kpi-value c-cyan">{inspectable_cnt}</div>
            <div class="kpi-foot">Out of {len(report.parts)} BOM parts</div>
          </div>
          <div class="kpi-card">
            <div class="kpi-label">Present</div>
            <div class="kpi-value c-green">{c['PRESENT']}</div>
            <div class="kpi-foot">Score ≥ {present_min:.2f}</div>
          </div>
          <div class="kpi-card">
            <div class="kpi-label">Absent (Missing)</div>
            <div class="kpi-value {'c-red' if c['ABSENT'] > 0 else 'c-slate'}">{c['ABSENT']}</div>
            <div class="kpi-foot">Score ≤ {absent_max:.2f}</div>
          </div>
          <div class="kpi-card">
            <div class="kpi-label">Review Queue</div>
            <div class="kpi-value {'c-amber' if c['UNCERTAIN'] > 0 else 'c-slate'}">{c['UNCERTAIN']}</div>
            <div class="kpi-foot">Borderline band</div>
          </div>
          <div class="kpi-card">
            <div class="kpi-label">Occluded Skipped</div>
            <div class="kpi-value c-slate">{c['OCCLUDED_IN_VIEW']}</div>
            <div class="kpi-foot">0-px / grazing slivers</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # --- 4 Command Tabs ---
    tab_xray, tab_forensic, tab_matrix, tab_ps2 = st.tabs([
        "⚡ X-Ray Scanner & Executive Panel",
        "🔬 Per-Part Forensic Microscope",
        "📊 Signal Waterfall & JSON",
        "🏗️ PS2: 3D Metrology Architecture",
    ])

    with tab_xray:
        cad_canvas, real_overlay = _build_xray_canvases(real_bgr, alignment, report)
        render_interactive_xray_scanner(
            cad_b64=_encode_bgr_to_b64_jpeg(cad_canvas),
            real_b64=_encode_bgr_to_b64_jpeg(real_overlay),
            image_name=f"{report.case_name} / {report.real_image_name}",
            verdict="PASS" if report.overall_pass else "FAIL",
        )

        st.markdown("#### Publication-Grade 3-Panel QA Report")
        panel_rgb = render_executive_3panel(real_bgr, alignment, report, save_path=None, dpi=180)
        st.image(panel_rgb, use_container_width=True)

        dl1, dl2 = st.columns(2)
        ok, png_buf = cv2.imencode(".png", cv2.cvtColor(panel_rgb, cv2.COLOR_RGB2BGR))
        if ok:
            dl1.download_button(
                "⬇ Download 3-Panel Executive Screenshot (PNG)",
                data=png_buf.tobytes(),
                file_name=f"{selected_real_path.stem}_inspection_panel.png",
                mime="image/png",
                use_container_width=True,
            )
        dl2.download_button(
            "⬇ Download Structured Audit Payload (JSON)",
            data=json.dumps(report.to_dict(), indent=2),
            file_name=f"{selected_real_path.stem}_report.json",
            mime="application/json",
            use_container_width=True,
        )

    with tab_forensic:
        inspected = sorted(
            [p for p in report.parts if p.status != PartStatus.OCCLUDED_IN_VIEW],
            key=lambda p: p.confidence,
        )
        labels = [
            f"{'🔴' if p.status == PartStatus.ABSENT else '🟡' if p.status == PartStatus.UNCERTAIN else '🟢'} "
            f"ID {p.stencil_value:02d}  |  {p.status.value:<9} ({p.confidence:.3f})  —  {p.name}"
            for p in inspected
        ]
        chosen_idx = st.selectbox(
            "Select Inspectable Component (Sorted by Lowest Confidence First)",
            range(len(inspected)),
            format_func=lambda i: labels[i],
        )
        part = inspected[chosen_idx]

        render_animated_signal_gauges(part, present_min, absent_max)

        strip = render_part_forensic_strip(part, tile=280)
        if strip is not None:
            st.image(strip, caption=f"4-Channel Forensic Evidence Strip — ID {part.stencil_value}: {part.name}", use_container_width=True)

        with st.expander("Raw Signal Diagnostics & Geometry Metadata", expanded=False):
            st.json(part.to_dict())

    with tab_matrix:
        render_signal_waterfall_chart(report.parts, present_min, absent_max)

        st.markdown("#### Complete BOM Inspection Ledger")
        rows = [
            {
                "ID": p.stencil_value,
                "Part Name": p.name,
                "Tier": p.tier.value,
                "Status": p.status.value,
                "Fused Score": round(p.confidence, 3) if p.status != PartStatus.OCCLUDED_IN_VIEW else None,
                "DINOv2": round(p.score_dinov2, 3) if p.score_dinov2 is not None else None,
                "SAM 2.1": round(p.score_sam2, 3) if p.score_sam2 is not None else None,
                "Edge": round(p.score_edge, 3) if p.score_edge is not None else None,
                "Clean Pixels": p.cleaned_pixels,
                "Reason": p.reason,
            }
            for p in report.parts
        ]
        st.dataframe(rows, use_container_width=True, hide_index=True)

        with st.expander("Full Exportable JSON Report", expanded=False):
            st.json(report.to_dict())

    with tab_ps2:
        render_ps2_architecture_explorer()


if __name__ == "__main__":
    main()