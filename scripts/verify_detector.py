"""
Sprint 3 Verification Gate & Per-Part Debug Mosaic Exporter.

Runs alignment + 3-signal presence detection (DINOv2 + SAM 2.1 + Edge),
prints a full per-part scorecard sorted by fused score (lowest first so
ABSENT / UNCERTAIN parts jump out immediately), saves JSON reports, and
renders a per-part diagnostic strip mosaic for visual error analysis.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.alignment import align_cad_to_real
from src.inspector import InspectionReport, MultiSignalInspector, PartInspectionResult, PartStatus
from src.schema import load_case, load_config, load_image_bgr_and_alpha

STATUS_COLORS_BGR = {
    PartStatus.PRESENT: (80, 200, 110),
    PartStatus.ABSENT: (60, 60, 235),
    PartStatus.UNCERTAIN: (0, 185, 255),
    PartStatus.OCCLUDED_IN_VIEW: (150, 150, 150),
}


def _fit_square(img: np.ndarray, size: int = 220) -> np.ndarray:
    h, w = img.shape[:2]
    scale = min(size / float(w), size / float(h))
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC)
    canvas = np.full((size, size, 3), 24, dtype=np.uint8)
    ox, oy = (size - nw) // 2, (size - nh) // 2
    canvas[oy : oy + nh, ox : ox + nw] = resized
    return canvas


def _draw_contour_overlay(img_bgr: np.ndarray, mask: np.ndarray, color: tuple[int, int, int]) -> np.ndarray:
    out = img_bgr.copy()
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, contours, -1, color, 2)
    return out


def _render_debug_mosaic(report: InspectionReport, save_path: Path, tile: int = 210) -> None:
    inspected = [p for p in report.parts if p.status != PartStatus.OCCLUDED_IN_VIEW and p.debug_artifacts]
    if not inspected:
        return

    # Sort ascending by confidence so ABSENT and UNCERTAIN parts appear at the top
    inspected.sort(key=lambda p: p.confidence)

    rows: list[np.ndarray] = []
    info_w = 340

    for p in inspected:
        art = p.debug_artifacts
        cad_vis = _draw_contour_overlay(art["cad_crop"], art["part_mask"], (255, 255, 0))
        real_vis = _draw_contour_overlay(art["real_crop"], art["part_mask"], (0, 255, 255))

        # SAM overlay: blue = predicted SAM mask, yellow = CAD contour, green/red dots = +/- prompts
        sam_vis = art["real_crop"].copy()
        sam_tint = sam_vis.copy()
        sam_tint[art["sam_mask"] > 0] = (230, 140, 40)
        cv2.addWeighted(sam_tint, 0.45, sam_vis, 0.55, 0, sam_vis)
        sam_vis = _draw_contour_overlay(sam_vis, art["part_mask"], (0, 255, 255))
        for pt in art["sam_pos_pts"]:
            cv2.circle(sam_vis, pt, 4, (60, 240, 80), -1)
        for pt in art["sam_neg_pts"]:
            cv2.circle(sam_vis, pt, 4, (60, 60, 240), -1)

        edge_vis = art["edge_vis"]

        p1 = _fit_square(cad_vis, tile)
        p2 = _fit_square(real_vis, tile)
        p3 = _fit_square(sam_vis, tile)
        p4 = _fit_square(edge_vis, tile)

        for panel, label in ((p1, "CAD + Mask"), (p2, "Real + Mask"), (p3, "SAM2 + Prompts"), (p4, "Edge Match")):
            cv2.rectangle(panel, (0, 0), (145, 22), (18, 18, 18), -1)
            cv2.putText(panel, label, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (235, 235, 235), 1, cv2.LINE_AA)

        info = np.full((tile, info_w, 3), 28, dtype=np.uint8)
        badge_col = STATUS_COLORS_BGR[p.status]
        cv2.rectangle(info, (0, 0), (info_w, 36), badge_col, -1)
        cv2.putText(
            info,
            f"ID {p.stencil_value:2d} | {p.status.value} ({p.confidence:.3f})",
            (10, 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            (15, 15, 15),
            2,
            cv2.LINE_AA,
        )

        diag = p.diagnostics
        lines = [
            f"{p.name[:34]}",
            f"Tier: {p.tier.value} | px: {p.cleaned_pixels} | r={p.max_inscribed_radius_px:.1f}px",
            f"DINOv2: {p.score_dinov2:.3f} (sim={diag['dinov2_sim_fg']:.2f}, m={diag['dinov2_margin']:+.2f})",
            f"SAM 2 : {p.score_sam2:.3f} (IoU={diag['sam2_iou']:.2f}, BF1={diag['sam2_bf1']:.2f})",
            f"Edge  : {p.score_edge:.3f} (dir={diag['edge_dir_agree']:.2f}, grad={diag['edge_grad_ratio']:.2f})",
            f"SAM backend: {diag['sam2_backend']}",
        ]
        for idx, txt in enumerate(lines):
            cv2.putText(
                info,
                txt,
                (10, 62 + idx * 24),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (235, 235, 235),
                1,
                cv2.LINE_AA,
            )

        sep = np.full((tile, 3, 3), 65, dtype=np.uint8)
        row = np.hstack([p1, sep, p2, sep, p3, sep, p4, sep, info])
        rows.append(row)

    h_sep = np.full((3, rows[0].shape[1], 3), 75, dtype=np.uint8)
    stacked = rows[0]
    for r in rows[1:]:
        stacked = np.vstack([stacked, h_sep, r])

    save_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(save_path), stacked)


def _print_report_table(report: InspectionReport, elapsed: float) -> None:
    c = report.counts
    print("=" * 102)
    print(
        f"INSPECTION: {report.case_name} / {report.real_image_name} | "
        f"Overall={'PASS' if report.overall_pass else 'FAIL'} | "
        f"PRESENT={c['PRESENT']} ABSENT={c['ABSENT']} UNCERTAIN={c['UNCERTAIN']} OCCLUDED={c['OCCLUDED_IN_VIEW']} | "
        f"{elapsed:.2f}s"
    )
    print("-" * 102)
    print(
        f"{'ID':>3} | {'Tier':<7} | {'CleanPx':>8} | {'Rad':>5} | "
        f"{'DINO':>5} | {'SAM2':>5} | {'Edge':>5} | {'Final':>5} | {'Status':<16} | Name"
    )
    print("-" * 102)

    ordered = sorted(
        report.parts,
        key=lambda p: (1 if p.status == PartStatus.OCCLUDED_IN_VIEW else 0, p.confidence),
    )
    for p in ordered:
        d_s = f"{p.score_dinov2:.3f}" if p.score_dinov2 is not None else "  -  "
        s_s = f"{p.score_sam2:.3f}" if p.score_sam2 is not None else "  -  "
        e_s = f"{p.score_edge:.3f}" if p.score_edge is not None else "  -  "
        f_s = f"{p.confidence:.3f}" if p.status != PartStatus.OCCLUDED_IN_VIEW else "  -  "
        suffix = f" [{p.reason}]" if p.status == PartStatus.OCCLUDED_IN_VIEW else ""
        print(
            f"{p.stencil_value:>3} | {p.tier.value:<7} | {p.cleaned_pixels:>8} | {p.max_inscribed_radius_px:>5.1f} | "
            f"{d_s:>5} | {s_s:>5} | {e_s:>5} | {f_s:>5} | {p.status.value:<16} | {p.name}{suffix}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify Sprint 3 multi-signal presence detector.")
    parser.add_argument("--case", type=Path, required=True, help="Path to a single case folder (Case 1 or TestCase2).")
    parser.add_argument("--real", type=str, default=None, help="Optional single real filename (e.g. BG_00_TestImage.png).")
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs" / "default.yaml")
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "outputs" / "detector_debug")
    args = parser.parse_args()

    cfg = load_config(args.config)
    case = load_case(args.case, cfg)
    inspector = MultiSignalInspector(cfg)

    targets = [args.case / args.real] if args.real else case.real_paths
    case_out = args.out / case.case_dir.name
    case_out.mkdir(parents=True, exist_ok=True)

    for real_path in targets:
        t0 = time.perf_counter()
        real_bgr, _ = load_image_bgr_and_alpha(real_path)
        align_res = align_cad_to_real(case, real_bgr, cfg)
        report = inspector.inspect(
            case=case,
            real_bgr=real_bgr,
            alignment=align_res,
            real_image_name=real_path.name,
            keep_debug_artifacts=True,
        )
        elapsed = time.perf_counter() - t0

        _print_report_table(report, elapsed)

        json_path = case_out / f"{real_path.stem}_report.json"
        with json_path.open("w", encoding="utf-8") as f:
            json.dump(report.to_dict(), f, indent=2)

        mosaic_path = case_out / f"{real_path.stem}_debug_mosaic.png"
        _render_debug_mosaic(report, mosaic_path)
        print(f"Saved report -> {json_path}")
        print(f"Saved debug mosaic -> {mosaic_path}\n")


if __name__ == "__main__":
    main()