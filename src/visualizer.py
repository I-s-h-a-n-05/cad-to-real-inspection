"""
Sprint 4: High-Impact 300-DPI 3-Panel Executive Inspection Visualizer.

Panels:
  1. CAD Reference: Aligned FG render with clean outlines and pill ID badges.
  2. Real Inspection Overlay:
       - PRESENT   : 20% emerald tint + crisp solid emerald contour + badge.
       - ABSENT    : 30% crimson diagonal-hatch fill + dashed bright-red silhouette
                     + high-contrast `[ID # | MISSING]` callout box with leader line.
       - UNCERTAIN : 22% amber tint + dashed amber contour + `[ID # | REVIEW]` callout.
  3. Executive QA Sidebar:
       - PASS / FAIL status banner
       - KPI tiles (Inspectable / Present / Absent / Uncertain / Occluded)
       - Alignment telemetry strip
       - Sorted per-part QA table (ABSENT & UNCERTAIN pinned at top)
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np

from src.alignment import AlignmentResult
from src.inspector import InspectionReport, PartInspectionResult, PartStatus
from src.schema import PartTier

# High-contrast executive palette (BGR for OpenCV)
PALETTE_BGR = {
    PartStatus.PRESENT: (110, 200, 65),      # Emerald green
    PartStatus.ABSENT: (55, 55, 240),        # Vivid crimson
    PartStatus.UNCERTAIN: (15, 180, 245),    # Amber gold
    PartStatus.OCCLUDED_IN_VIEW: (150, 150, 150),
}

PALETTE_HEX = {
    PartStatus.PRESENT: "#16A34A",
    PartStatus.ABSENT: "#DC2626",
    PartStatus.UNCERTAIN: "#D97706",
    PartStatus.OCCLUDED_IN_VIEW: "#64748B",
}


def shorten_part_name(name: str, max_len: int = 24) -> str:
    """Compact long CAD instance strings while preserving the distinguishing suffix."""
    if len(name) <= max_len:
        return name
    if "hex nut" in name.lower() and "." in name:
        suffix = name.split("_")[-1]
        return f"hex_nut_{suffix}"[:max_len]
    head = max_len - 10
    return f"{name[:head]}...{name[-7:]}"


def _draw_dashed_contours(
    img: np.ndarray,
    contours: list[np.ndarray],
    color: tuple[int, int, int],
    thickness: int = 3,
    dash_px: int = 12,
    gap_px: int = 8,
) -> None:
    """Draw clean dashed contours along OpenCV polygon chains."""
    period = dash_px + gap_px
    for cnt in contours:
        pts = cnt.reshape(-1, 2)
        if len(pts) < 2:
            continue
        acc = 0.0
        n = len(pts)
        for i in range(n):
            p1 = pts[i].astype(np.float32)
            p2 = pts[(i + 1) % n].astype(np.float32)
            seg_len = float(np.linalg.norm(p2 - p1))
            if seg_len < 1e-3:
                continue
            direction = (p2 - p1) / seg_len
            d = 0.0
            while d < seg_len:
                phase = (acc + d) % period
                if phase < dash_px:
                    step = min(dash_px - phase, seg_len - d)
                    q1 = tuple(np.round(p1 + direction * d).astype(int))
                    q2 = tuple(np.round(p1 + direction * (d + step)).astype(int))
                    cv2.line(img, q1, q2, color, thickness, cv2.LINE_AA)
                    d += step
                else:
                    d += min(period - phase, seg_len - d)
            acc += seg_len


def _apply_diagonal_hatch(
    img: np.ndarray,
    mask: np.ndarray,
    color_bgr: tuple[int, int, int],
    alpha_fill: float = 0.24,
    alpha_stripe: float = 0.65,
    spacing: int = 14,
    stripe_w: int = 4,
) -> None:
    """Fill mask region with semi-transparent tint + crisp diagonal warning stripes."""
    ys, xs = np.where(mask > 0)
    if ys.size == 0:
        return
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1

    roi = img[y0:y1, x0:x1].astype(np.float32)
    m_sub = mask[y0:y1, x0:x1] > 0

    yy, xx = np.ogrid[y0:y1, x0:x1]
    stripes = (((yy + xx) % spacing) < stripe_w) & m_sub
    base = m_sub & (~stripes)

    col = np.array(color_bgr, dtype=np.float32)
    roi[base] = roi[base] * (1.0 - alpha_fill) + col * alpha_fill
    roi[stripes] = roi[stripes] * (1.0 - alpha_stripe) + col * alpha_stripe
    img[y0:y1, x0:x1] = np.clip(roi, 0, 255).astype(np.uint8)


def _draw_pill_badge(
    img: np.ndarray,
    text: str,
    anchor_xy: tuple[int, int],
    bg_bgr: tuple[int, int, int],
    fg_bgr: tuple[int, int, int] = (255, 255, 255),
    font_scale: float = 0.62,
    thickness: int = 2,
    leader_target: Optional[tuple[int, int]] = None,
) -> tuple[int, int, int, int]:
    """Draw a high-legibility pill label with optional leader line."""
    h, w = img.shape[:2]
    (tw, th), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
    pad_x, pad_y = 9, 6
    bw = tw + 2 * pad_x
    bh = th + baseline + 2 * pad_y

    bx = int(np.clip(anchor_xy[0] - bw // 2, 8, max(8, w - bw - 8)))
    by = int(np.clip(anchor_xy[1] - bh // 2, 8, max(8, h - bh - 8)))

    if leader_target is not None:
        cx_box = bx + bw // 2
        cy_box = by + bh // 2
        cv2.line(img, leader_target, (cx_box, cy_box), (20, 20, 20), 4, cv2.LINE_AA)
        cv2.line(img, leader_target, (cx_box, cy_box), bg_bgr, 2, cv2.LINE_AA)
        cv2.circle(img, leader_target, 5, bg_bgr, -1, cv2.LINE_AA)

    # Dark drop border + crisp pill fill
    cv2.rectangle(img, (bx - 2, by - 2), (bx + bw + 2, by + bh + 2), (18, 18, 18), -1)
    cv2.rectangle(img, (bx, by), (bx + bw, by + bh), bg_bgr, -1)
    cv2.putText(
        img,
        text,
        (bx + pad_x, by + pad_y + th),
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        fg_bgr,
        thickness,
        cv2.LINE_AA,
    )
    return (bx, by, bx + bw, by + bh)


def _part_binary_mask_full(warped_mask: np.ndarray, part: PartInspectionResult) -> np.ndarray:
    """Recover clean full-resolution binary mask for a part inside its crop box."""
    h, w = warped_mask.shape[:2]
    out = np.zeros((h, w), dtype=np.uint8)
    if part.crop_box_xyxy is None:
        return out
    x0, y0, x1, y1 = part.crop_box_xyxy
    if part.debug_artifacts and "part_mask" in part.debug_artifacts:
        pm = part.debug_artifacts["part_mask"]
        out[y0 : y1 + 1, x0 : x1 + 1] = pm
        return out

    sub = (warped_mask[y0 : y1 + 1, x0 : x1 + 1] == part.stencil_value).astype(np.uint8) * 255
    if part.bbox_xyxy is not None:
        bx0, by0, bx1, by1 = part.bbox_xyxy
        gate = np.zeros_like(sub)
        gate[
            max(0, by0 - y0) : min(sub.shape[0], by1 - y0 + 1),
            max(0, bx0 - x0) : min(sub.shape[1], bx1 - x0 + 1),
        ] = 255
        sub = cv2.bitwise_and(sub, gate)
    out[y0 : y1 + 1, x0 : x1 + 1] = sub
    return out


def _mask_anchor_point(mask: np.ndarray) -> tuple[int, int]:
    """Find a visually centered interior point (max distance transform) for badges."""
    ys, xs = np.where(mask > 0)
    if ys.size == 0:
        return (0, 0)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    sub = (mask[y0:y1, x0:x1] > 0).astype(np.uint8)
    dist = cv2.distanceTransform(sub, cv2.DIST_L2, 5)
    _, _, _, max_loc = cv2.minMaxLoc(dist)
    return (x0 + max_loc[0], y0 + max_loc[1])


def render_cad_reference_panel(
    alignment: AlignmentResult,
    report: InspectionReport,
) -> np.ndarray:
    """Panel 1: Aligned CAD Reference with color-coded contours and ID pills."""
    canvas = alignment.warped_fg_bgr.copy()
    h, w = canvas.shape[:2]
    scale_f = max(0.55, w / 2200.0)
    line_t = max(2, int(round(w / 750.0)))

    inspected = [p for p in report.parts if p.status != PartStatus.OCCLUDED_IN_VIEW]
    # Draw MACRO first, then MEDIUM/SMALL on top
    inspected.sort(key=lambda p: (0 if p.tier == PartTier.MACRO else 1, -p.cleaned_pixels))

    for p in inspected:
        m = _part_binary_mask_full(alignment.warped_mask, p)
        if not np.any(m > 0):
            continue
        contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        col = PALETTE_BGR[p.status]
        cv2.drawContours(canvas, contours, -1, col, line_t, cv2.LINE_AA)

        if p.tier == PartTier.MACRO and p.bbox_xyxy is not None:
            bx0, by0, bx1, by1 = p.bbox_xyxy
            ax = min(w - 60, bx0 + 70)
            ay = min(h - 40, by0 + 42)
            _draw_pill_badge(canvas, f"#{p.stencil_value}", (ax, ay), col, font_scale=scale_f * 0.85)
        else:
            cx, cy = _mask_anchor_point(m)
            # Offset washer labels slightly outward so concentric nut + washer badges don't collide
            if "washer" in p.name.lower():
                ys, xs = np.where(m > 0)
                ay = max(24, int(ys.min()) - 22)
                ax = int(np.mean(xs))
                _draw_pill_badge(
                    canvas, f"#{p.stencil_value}", (ax, ay), col,
                    font_scale=scale_f * 0.78, leader_target=(cx, cy)
                )
            else:
                _draw_pill_badge(canvas, f"#{p.stencil_value}", (cx, cy), col, font_scale=scale_f * 0.78)

    return canvas


def render_real_overlay_panel(
    real_bgr: np.ndarray,
    alignment: AlignmentResult,
    report: InspectionReport,
) -> np.ndarray:
    """Panel 2: Real photograph with green present tint, red hatched missing silhouettes & callouts."""
    canvas = real_bgr.copy()
    h, w = canvas.shape[:2]
    scale_f = max(0.58, w / 2100.0)
    line_t = max(2, int(round(w / 680.0)))

    inspected = [p for p in report.parts if p.status != PartStatus.OCCLUDED_IN_VIEW]
    # Layer order: MACRO present -> non-MACRO present -> UNCERTAIN -> ABSENT (highest visibility)
    order_rank = {PartStatus.PRESENT: 1, PartStatus.UNCERTAIN: 2, PartStatus.ABSENT: 3}
    inspected.sort(key=lambda p: (0 if p.tier == PartTier.MACRO else 1, order_rank[p.status]))

    placed_callouts: list[tuple[int, int, int, int]] = []

    for p in inspected:
        m = _part_binary_mask_full(alignment.warped_mask, p)
        if not np.any(m > 0):
            continue
        contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        col = PALETTE_BGR[p.status]

        if p.status == PartStatus.PRESENT:
            alpha = 0.10 if p.tier == PartTier.MACRO else 0.22
            tint = canvas.copy()
            tint[m > 0] = col
            cv2.addWeighted(tint, alpha, canvas, 1.0 - alpha, 0, canvas)
            cv2.drawContours(canvas, contours, -1, col, line_t, cv2.LINE_AA)
            if p.tier != PartTier.MACRO:
                cx, cy = _mask_anchor_point(m)
                if "washer" not in p.name.lower():
                    _draw_pill_badge(
                        canvas, f"#{p.stencil_value}", (cx, cy), (35, 130, 50),
                        font_scale=scale_f * 0.70, thickness=2,
                    )

        elif p.status == PartStatus.UNCERTAIN:
            tint = canvas.copy()
            tint[m > 0] = col
            cv2.addWeighted(tint, 0.22, canvas, 0.78, 0, canvas)
            _draw_dashed_contours(canvas, contours, col, thickness=line_t + 1, dash_px=14, gap_px=8)

            ys, xs = np.where(m > 0)
            cx, cy = _mask_anchor_point(m)
            label_y = max(36, int(ys.min()) - 38)
            label_x = int(np.clip(np.mean(xs), 140, w - 140))
            for bx0, by0, bx1, by1 in placed_callouts:
                if abs(label_x - (bx0 + bx1) // 2) < 220 and abs(label_y - (by0 + by1) // 2) < 48:
                    label_y = min(h - 36, int(ys.max()) + 44)
            tag = f"ID {p.stencil_value} | REVIEW ({p.confidence:.2f})"
            box = _draw_pill_badge(
                canvas, tag, (label_x, label_y), (10, 145, 225),
                fg_bgr=(15, 15, 15), font_scale=scale_f * 0.85, thickness=2, leader_target=(cx, cy),
            )
            placed_callouts.append(box)

        elif p.status == PartStatus.ABSENT:
            _apply_diagonal_hatch(canvas, m, col, alpha_fill=0.25, alpha_stripe=0.72, spacing=14, stripe_w=4)
            _draw_dashed_contours(canvas, contours, (255, 255, 255), thickness=line_t + 3, dash_px=14, gap_px=8)
            _draw_dashed_contours(canvas, contours, col, thickness=line_t + 1, dash_px=14, gap_px=8)

            ys, xs = np.where(m > 0)
            cx, cy = _mask_anchor_point(m)
            label_y = max(42, int(ys.min()) - 42)
            label_x = int(np.clip(np.mean(xs), 170, w - 170))
            for bx0, by0, bx1, by1 in placed_callouts:
                if abs(label_x - (bx0 + bx1) // 2) < 260 and abs(label_y - (by0 + by1) // 2) < 52:
                    label_y = min(h - 42, int(ys.max()) + 48)
            tag = f"ID {p.stencil_value} | MISSING ({shorten_part_name(p.name, 16)})"
            box = _draw_pill_badge(
                canvas, tag, (label_x, label_y), (35, 35, 220),
                fg_bgr=(255, 255, 255), font_scale=scale_f * 0.90, thickness=2, leader_target=(cx, cy),
            )
            placed_callouts.append(box)

    return canvas


def render_executive_3panel(
    real_bgr: np.ndarray,
    alignment: AlignmentResult,
    report: InspectionReport,
    save_path: Optional[Path] = None,
    dpi: int = 300,
) -> np.ndarray:
    """
    Build the publication-grade 300-DPI 3-panel executive inspection composite.
    Returns the rendered RGB numpy image and optionally saves to `save_path`.
    """
    cad_panel_rgb = cv2.cvtColor(render_cad_reference_panel(alignment, report), cv2.COLOR_BGR2RGB)
    real_panel_rgb = cv2.cvtColor(render_real_overlay_panel(real_bgr, alignment, report), cv2.COLOR_BGR2RGB)

    fig = plt.figure(figsize=(20.0, 8.2), dpi=dpi, facecolor="#0F172A")
    gs = gridspec.GridSpec(
        1, 3,
        width_ratios=[1.15, 1.15, 0.95],
        wspace=0.04,
        left=0.015, right=0.985, top=0.89, bottom=0.04,
    )

    # Top Figure Header
    fig.text(
        0.015, 0.945,
        f"CAD-to-Real Automated Quality Inspection  |  {report.case_name} / {report.real_image_name}",
        color="#F8FAFC", fontsize=15, fontweight="bold", family="DejaVu Sans",
    )
    fig.text(
        0.015, 0.915,
        f"Resolution: {report.image_width}x{report.image_height}   |   "
        f"Alignment: {report.alignment_method} (shift={report.alignment_shift_px[0]:+.1f}, "
        f"{report.alignment_shift_px[1]:+.1f}px, scale={report.alignment_scale:.4f}, "
        f"ECC={report.alignment_score_after:.3f})   |   "
        f"Ensemble: DINOv2 + SAM 2.1 + Directional Edge",
        color="#94A3B8", fontsize=9.5, family="DejaVu Sans",
    )

    # Panel 1: CAD Reference
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.imshow(cad_panel_rgb)
    ax1.set_title("1. CAD Reference (Aligned Part Blueprint)", color="#E2E8F0", fontsize=11.5, fontweight="bold", pad=8)
    ax1.axis("off")
    for sp in ax1.spines.values():
        sp.set_edgecolor("#334155")

    # Panel 2: Real Inspection Overlay
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.imshow(real_panel_rgb)
    ax2.set_title("2. Real Photograph Inspection Overlay", color="#E2E8F0", fontsize=11.5, fontweight="bold", pad=8)
    ax2.axis("off")

    # Panel 3: Executive QA Sidebar
    ax3 = fig.add_subplot(gs[0, 2])
    ax3.set_facecolor("#1E293B")
    ax3.set_xlim(0, 1)
    ax3.set_ylim(0, 1)
    ax3.axis("off")

    c = report.counts
    inspected_n = len(report.parts) - c["OCCLUDED_IN_VIEW"]
    is_pass = report.overall_pass

    # Pass / Fail Banner
    banner_color = "#15803D" if is_pass else "#B91C1C"
    banner_text = "INSPECTION PASSED" if is_pass else "INSPECTION FAILED"
    banner_sub = (
        f"All {inspected_n} visible components verified present"
        if is_pass
        else f"{c['ABSENT']} missing, {c['UNCERTAIN']} flagged for review"
    )
    ax3.add_patch(
        patches.FancyBboxPatch(
            (0.03, 0.875), 0.94, 0.105,
            boxstyle="round,pad=0.012,rounding_size=0.02",
            facecolor=banner_color, edgecolor="none",
        )
    )
    ax3.text(0.50, 0.943, banner_text, color="#FFFFFF", fontsize=13.5, fontweight="bold", ha="center", va="center")
    ax3.text(0.50, 0.900, banner_sub, color="#F1F5F9", fontsize=9.0, ha="center", va="center")

    # KPI Tiles Row
    kpis = [
        ("VISIBLE", str(inspected_n), "#38BDF8"),
        ("PRESENT", str(c["PRESENT"]), "#22C55E"),
        ("ABSENT", str(c["ABSENT"]), "#EF4444"),
        ("REVIEW", str(c["UNCERTAIN"]), "#F59E0B"),
        ("OCCLUDED", str(c["OCCLUDED_IN_VIEW"]), "#94A3B8"),
    ]
    tile_w = 0.178
    for idx, (lbl, val, accent) in enumerate(kpis):
        x_left = 0.03 + idx * (tile_w + 0.012)
        ax3.add_patch(
            patches.FancyBboxPatch(
                (x_left, 0.765), tile_w, 0.090,
                boxstyle="round,pad=0.006,rounding_size=0.015",
                facecolor="#0F172A", edgecolor="#334155", linewidth=1.0,
            )
        )
        ax3.text(x_left + tile_w / 2, 0.822, val, color=accent, fontsize=13, fontweight="bold", ha="center", va="center")
        ax3.text(x_left + tile_w / 2, 0.783, lbl, color="#94A3B8", fontsize=7.0, fontweight="bold", ha="center", va="center")

    # Legend Strip
    legend_y = 0.725
    ax3.add_patch(patches.Rectangle((0.03, legend_y - 0.01), 0.03, 0.02, facecolor="#16A34A"))
    ax3.text(0.07, legend_y, "Present", color="#CBD5E1", fontsize=8.0, va="center")
    ax3.add_patch(patches.Rectangle((0.23, legend_y - 0.01), 0.03, 0.02, facecolor="#DC2626", hatch="///", edgecolor="#FCA5A5"))
    ax3.text(0.27, legend_y, "Absent (Missing)", color="#CBD5E1", fontsize=8.0, va="center")
    ax3.add_patch(patches.Rectangle((0.55, legend_y - 0.01), 0.03, 0.02, facecolor="#D97706"))
    ax3.text(0.59, legend_y, "Uncertain (QA Review)", color="#CBD5E1", fontsize=8.0, va="center")

    # Per-Part Sorted Table (ABSENT -> UNCERTAIN -> PRESENT)
    status_priority = {PartStatus.ABSENT: 0, PartStatus.UNCERTAIN: 1, PartStatus.PRESENT: 2}
    visible_parts = [p for p in report.parts if p.status != PartStatus.OCCLUDED_IN_VIEW]
    visible_parts.sort(key=lambda p: (status_priority[p.status], p.confidence))

    table_top = 0.685
    row_h = min(0.038, 0.60 / max(len(visible_parts) + 1, 8))

    # Table Header Bar
    ax3.add_patch(patches.Rectangle((0.03, table_top - row_h), 0.94, row_h, facecolor="#0F172A"))
    headers = [(0.05, "ID"), (0.14, "Component"), (0.56, "D/S/E"), (0.76, "Status"), (0.95, "Score")]
    for hx, htxt in headers:
        ha = "right" if htxt == "Score" else "left"
        ax3.text(hx, table_top - row_h / 2, htxt, color="#94A3B8", fontsize=8.0, fontweight="bold", ha=ha, va="center")

    max_rows = min(len(visible_parts), 16)
    for r_idx, p in enumerate(visible_parts[:max_rows]):
        y_bot = table_top - (r_idx + 2) * row_h
        if p.status == PartStatus.ABSENT:
            row_bg = "#3B1219"
        elif p.status == PartStatus.UNCERTAIN:
            row_bg = "#3A280C"
        else:
            row_bg = "#1E293B" if r_idx % 2 == 0 else "#162032"

        ax3.add_patch(patches.Rectangle((0.03, y_bot), 0.94, row_h, facecolor=row_bg, edgecolor="#334155", linewidth=0.4))
        yc = y_bot + row_h / 2
        st_col = PALETTE_HEX[p.status]
        dse_str = f"{p.score_dinov2:.2f}/{p.score_sam2:.2f}/{p.score_edge:.2f}"

        ax3.text(0.05, yc, f"{p.stencil_value:02d}", color="#F8FAFC", fontsize=8.0, fontweight="bold", va="center")
        ax3.text(0.14, yc, shorten_part_name(p.name, 22), color="#E2E8F0", fontsize=7.8, va="center")
        ax3.text(0.56, yc, dse_str, color="#94A3B8", fontsize=7.2, family="monospace", va="center")
        ax3.text(0.76, yc, p.status.value, color=st_col, fontsize=7.8, fontweight="bold", va="center")
        ax3.text(0.95, yc, f"{p.confidence:.2f}", color="#F8FAFC", fontsize=8.0, fontweight="bold", ha="right", va="center")

    # Footer note on occluded parts
    ax3.text(
        0.03, 0.025,
        f"* {c['OCCLUDED_IN_VIEW']} additional CAD parts are hidden/occluded from this camera angle (excluded).",
        color="#94A3B8", fontsize=7.5, style="italic", va="center",
    )

    fig.canvas.draw()
    rgba = np.asarray(fig.canvas.buffer_rgba())
    rgb_out = rgba[:, :, :3].copy()

    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(str(save_path), dpi=dpi, facecolor=fig.get_facecolor())

    plt.close(fig)
    return rgb_out


def render_part_forensic_strip(part: PartInspectionResult, tile: int = 240) -> Optional[np.ndarray]:
    """Render a 4-column RGB forensic strip (CAD | Real | SAM2 | Edge) for Streamlit or mosaics."""
    if not part.debug_artifacts:
        return None
    art = part.debug_artifacts

    def _fit(img: np.ndarray) -> np.ndarray:
        h, w = img.shape[:2]
        sc = min(tile / float(w), tile / float(h))
        nw, nh = max(1, int(round(w * sc))), max(1, int(round(h * sc)))
        r = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA if sc < 1.0 else cv2.INTER_CUBIC)
        c = np.full((tile, tile, 3), 20, dtype=np.uint8)
        ox, oy = (tile - nw) // 2, (tile - nh) // 2
        c[oy : oy + nh, ox : ox + nw] = r
        return c

    def _contour(img: np.ndarray, mask: np.ndarray, color: tuple[int, int, int]) -> np.ndarray:
        out = img.copy()
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, cnts, -1, color, 2)
        return out

    cad_vis = _contour(art["cad_crop"], art["part_mask"], (255, 255, 0))
    real_vis = _contour(art["real_crop"], art["part_mask"], (0, 255, 255))

    sam_vis = art["real_crop"].copy()
    tint = sam_vis.copy()
    tint[art["sam_mask"] > 0] = (230, 140, 40)
    cv2.addWeighted(tint, 0.45, sam_vis, 0.55, 0, sam_vis)
    sam_vis = _contour(sam_vis, art["part_mask"], (0, 255, 255))
    for pt in art["sam_pos_pts"]:
        cv2.circle(sam_vis, pt, 4, (60, 240, 80), -1)
    for pt in art["sam_neg_pts"]:
        cv2.circle(sam_vis, pt, 4, (60, 60, 240), -1)

    panels = [
        (_fit(cad_vis), "1. CAD + Mask"),
        (_fit(real_vis), "2. Real + Mask"),
        (_fit(sam_vis), "3. SAM 2.1 + Prompts"),
        (_fit(art["edge_vis"]), "4. Directional Edges"),
    ]
    labeled = []
    for p_img, title in panels:
        cv2.rectangle(p_img, (0, 0), (tile, 26), (15, 23, 42), -1)
        cv2.putText(p_img, title, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (240, 240, 240), 1, cv2.LINE_AA)
        labeled.append(p_img)

    sep = np.full((tile, 4, 3), 51, dtype=np.uint8)
    strip_bgr = np.hstack([labeled[0], sep, labeled[1], sep, labeled[2], sep, labeled[3]])
    return cv2.cvtColor(strip_bgr, cv2.COLOR_BGR2RGB)