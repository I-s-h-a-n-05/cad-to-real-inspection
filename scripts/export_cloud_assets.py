"""
Export lightweight pixel-aligned X-Ray CAD & Real overlay JPEGs for Streamlit Cloud.

Reads existing `outputs/<case>/*_report.json` files (no DINOv2/SAM2 re-run needed),
aligns the CAD render + stencil mask to each real photograph, and saves compact
`<stem>_xray_cad.jpg` and `<stem>_xray_real.jpg` pairs (~200 KB each).

Run once from repo root:
    python scripts/export_cloud_assets.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.alignment import AlignmentResult, align_cad_to_real
from src.schema import load_case, load_config, load_image_bgr_and_alpha


def _resize_max_width(img: np.ndarray, max_width: int = 1280) -> np.ndarray:
    h, w = img.shape[:2]
    if w <= max_width:
        return img
    scale = max_width / float(w)
    return cv2.resize(img, (max_width, int(round(h * scale))), interpolation=cv2.INTER_AREA)


def _build_xray_pair(
    real_bgr: np.ndarray,
    alignment: AlignmentResult,
    parts: list[dict[str, Any]],
) -> tuple[np.ndarray, np.ndarray]:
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

    # Blueprint backdrop for CAD layer
    cad_canvas = cad_crop.copy()
    cad_canvas[mask_crop == 0] = (28, 18, 12)  # Dark navy BGR

    real_overlay = real_crop.copy()
    ch, cw = real_overlay.shape[:2]
    yy, xx = np.indices((ch, cw))
    hatch = (((xx + yy) // 14) % 2 == 0)

    for p in parts:
        status = p.get("status", "")
        if status == "OCCLUDED_IN_VIEW":
            continue
        sid = int(p["stencil_value"])
        pm = (mask_crop == sid).astype(np.uint8)
        if not np.any(pm):
            continue
        contours, _ = cv2.findContours(pm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        if status == "PRESENT":
            cv2.drawContours(cad_canvas, contours, -1, (255, 229, 0), 3)
            overlay_fill = real_overlay.copy()
            overlay_fill[pm > 0] = (129, 185, 16)
            real_overlay = cv2.addWeighted(overlay_fill, 0.22, real_overlay, 0.78, 0)
            cv2.drawContours(real_overlay, contours, -1, (153, 211, 52), 4)
        elif status == "ABSENT":
            cv2.drawContours(cad_canvas, contours, -1, (94, 63, 244), 5)
            hatch_region = (pm > 0) & hatch
            solid_region = (pm > 0) & (~hatch)
            overlay_fill = real_overlay.copy()
            overlay_fill[hatch_region] = (80, 50, 255)
            overlay_fill[solid_region] = (40, 25, 160)
            real_overlay = cv2.addWeighted(overlay_fill, 0.45, real_overlay, 0.55, 0)
            cv2.drawContours(real_overlay, contours, -1, (110, 85, 255), 6)

            py, px = np.where(pm > 0)
            cx, cy = int(px.mean()), int(py.mean())
            label = f"MISSING ID:{sid}"
            x_a, y_a = max(4, cx - 105), max(4, cy - 26)
            x_b, y_b = min(cw - 4, cx + 105), min(ch - 4, cy + 16)
            cv2.rectangle(real_overlay, (x_a, y_a), (x_b, y_b), (20, 16, 48), -1)
            cv2.rectangle(real_overlay, (x_a, y_a), (x_b, y_b), (94, 63, 244), 2)
            cv2.putText(
                real_overlay,
                label,
                (max(10, cx - 94), max(22, cy + 4)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.72,
                (255, 240, 245),
                2,
                cv2.LINE_AA,
            )
        else:
            cv2.drawContours(cad_canvas, contours, -1, (11, 158, 245), 4)
            overlay_fill = real_overlay.copy()
            overlay_fill[pm > 0] = (11, 158, 245)
            real_overlay = cv2.addWeighted(overlay_fill, 0.30, real_overlay, 0.70, 0)
            cv2.drawContours(real_overlay, contours, -1, (36, 191, 251), 5)

    return _resize_max_width(cad_canvas), _resize_max_width(real_overlay)


def _resolve_case_dir(case_name: str) -> Path | None:
    if (REPO_ROOT / case_name / "FG_00.png").exists():
        return REPO_ROOT / case_name
    if case_name == REPO_ROOT.name and (REPO_ROOT / "FG_00.png").exists():
        return REPO_ROOT
    return None


def main() -> None:
    cfg = load_config(REPO_ROOT / "configs" / "default.yaml")
    outputs_dir = REPO_ROOT / "outputs"
    exported = 0

    for out_case_dir in sorted(outputs_dir.iterdir()):
        if not out_case_dir.is_dir():
            continue
        report_files = sorted(out_case_dir.glob("*_report.json"))
        if not report_files:
            continue

        case_dir = _resolve_case_dir(out_case_dir.name)
        if case_dir is None:
            print(f"[SKIP] Raw dataset folder not found for {out_case_dir.name}")
            continue

        case = load_case(case_dir, cfg)
        for rep_path in report_files:
            report = json.loads(rep_path.read_text(encoding="utf-8"))
            real_name = report["real_image_name"]
            real_path = case_dir / real_name
            if not real_path.exists():
                print(f"[SKIP] Missing real image: {real_path}")
                continue

            print(f"[EXPORT] {out_case_dir.name} / {real_name} ...")
            real_bgr, _ = load_image_bgr_and_alpha(real_path)
            alignment = align_cad_to_real(case, real_bgr, cfg)
            cad_img, real_img = _build_xray_pair(real_bgr, alignment, report["parts"])

            stem = rep_path.name.replace("_report.json", "")
            cad_out = out_case_dir / f"{stem}_xray_cad.jpg"
            real_out = out_case_dir / f"{stem}_xray_real.jpg"
            cv2.imwrite(str(cad_out), cad_img, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
            cv2.imwrite(str(real_out), real_img, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
            print(
                f"   -> {cad_out.name} ({cad_out.stat().st_size // 1024} KB), "
                f"{real_out.name} ({real_out.stat().st_size // 1024} KB)"
            )
            exported += 1

    print(f"\nDone! Exported {exported} X-Ray image pairs for Streamlit Cloud.")


if __name__ == "__main__":
    main()