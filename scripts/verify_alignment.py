"""
Sprint 2 Verification Gate:
  1. Loads Case 1 and Case 2 via src/schema.py.
  2. Aligns CAD (FG_00 + Mask_00_00) onto every BG_00*.png via src/alignment.py.
  3. Asserts strict lossless INTER_NEAREST stencil mask ID integrity.
  4. Saves side-by-side BEFORE (magenta) vs AFTER (cyan + yellow part contours)
     visual edge-overlay images for instant inspection in VS Code.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

# Ensure repository root is importable when invoked as `python scripts/verify_alignment.py`
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.alignment import align_cad_to_real, assert_lossless_mask
from src.schema import InspectionCase, load_case, load_config, load_image_bgr_and_alpha


def _make_edge_overlay(
    real_bgr: np.ndarray,
    fg_bgr: np.ndarray,
    stencil_mask: np.ndarray,
    edge_color_bgr: tuple[int, int, int],
    contour_color_bgr: tuple[int, int, int],
) -> np.ndarray:
    """Overlay CAD internal edges and per-part mask boundaries onto the Real image."""
    vis = real_bgr.copy()
    fg_mask = (stencil_mask > 0).astype(np.uint8) * 255

    # Internal CAD edges masked to CAD foreground
    fg_gray = cv2.cvtColor(fg_bgr, cv2.COLOR_BGR2GRAY)
    cad_edges = cv2.Canny(cv2.GaussianBlur(fg_gray, (3, 3), 0.8), 45, 130)
    cad_edges = cv2.bitwise_and(cad_edges, fg_mask)
    cad_edges = cv2.dilate(cad_edges, np.ones((3, 3), np.uint8), iterations=1)

    # Exact stencil part boundaries (highlights washers, nuts, and box seams)
    grad_x = cv2.Sobel(stencil_mask.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(stencil_mask.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3)
    part_borders = ((np.abs(grad_x) + np.abs(grad_y)) > 0).astype(np.uint8) * 255
    part_borders = cv2.dilate(part_borders, np.ones((2, 2), np.uint8), iterations=1)

    vis[cad_edges > 0] = edge_color_bgr
    vis[part_borders > 0] = contour_color_bgr
    return vis


def _draw_banner(img: np.ndarray, lines: list[str], bg_color: tuple[int, int, int]) -> np.ndarray:
    out = img.copy()
    banner_h = 24 + 34 * len(lines)
    overlay = out.copy()
    cv2.rectangle(overlay, (0, 0), (out.shape[1], banner_h), bg_color, -1)
    cv2.addWeighted(overlay, 0.72, out, 0.28, 0, out)
    for idx, text in enumerate(lines):
        y = 36 + idx * 34
        cv2.putText(
            out,
            text,
            (18, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.85,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
    return out


def verify_case(case_dir: Path, config: dict, out_dir: Path, max_preview_width: int = 2400) -> list[dict]:
    case: InspectionCase = load_case(case_dir, config)
    case_out = out_dir / case_dir.name
    case_out.mkdir(parents=True, exist_ok=True)

    bleed_parts = [p for p in case.visible_parts if p.has_stray_bleed]
    print("=" * 88)
    print(f"CASE: {case_dir}")
    print(
        f"  JSON key='{case.json_top_key}' | Stencil channel={case.stencil_channel_name} (idx={case.stencil_channel_idx}) "
        f"| Res={case.image_width}x{case.image_height}"
    )
    print(
        f"  Parts: total={len(case.parts)}, visible={len(case.visible_parts)}, "
        f"occluded={len(case.occluded_parts)}, orphaned_ids={case.orphaned_mask_ids}"
    )
    print(f"  Stray stencil-bleed bboxes cleaned: {len(bleed_parts)} parts")
    for p in bleed_parts[:5]:
        print(
            f"    - ID {p.stencil_value:2d} ({p.name}): raw={p.raw_bbox.width}x{p.raw_bbox.height} "
            f"-> primary={p.primary_bbox.width}x{p.primary_bbox.height} (px={p.visible_pixels})"
        )
    if len(bleed_parts) > 5:
        print(f"    ... and {len(bleed_parts) - 5} more.")

    rows: list[dict] = []
    for real_path in case.real_paths:
        t0 = time.perf_counter()
        real_bgr, _ = load_image_bgr_and_alpha(real_path)
        result = align_cad_to_real(case, real_bgr, config)
        elapsed = time.perf_counter() - t0

        # Explicit lossless INTER_NEAREST assertion (redundant check for verification gate)
        assert_lossless_mask(case.mask, result.warped_mask, expected_hw=real_bgr.shape[:2])
        orig_ids = set(int(v) for v in np.unique(case.mask))
        warped_ids = set(int(v) for v in np.unique(result.warped_mask))
        assert warped_ids.issubset(orig_ids | {0}), "Phantom stencil IDs found!"

        dx, dy = result.estimated_shift_px
        print(
            f"  [PASS] {real_path.name:24s} | method={result.method:28s} | "
            f"score: {result.score_before:.3f} -> {result.score_after:.3f} | "
            f"shift=({dx:+6.1f}, {dy:+6.1f})px | scale={result.estimated_scale:.3f} | "
            f"rot={result.estimated_rotation_deg:+5.2f}deg | IDs={len(warped_ids - {0})}/{len(orig_ids - {0})} | "
            f"{elapsed:.2f}s"
        )

        # Build Before vs After side-by-side overlay
        before_fg = (
            case.fg_bgr
            if case.fg_bgr.shape[:2] == real_bgr.shape[:2]
            else cv2.resize(case.fg_bgr, (real_bgr.shape[1], real_bgr.shape[0]), interpolation=cv2.INTER_LINEAR)
        )
        before_mask = (
            case.mask
            if case.mask.shape[:2] == real_bgr.shape[:2]
            else cv2.resize(case.mask, (real_bgr.shape[1], real_bgr.shape[0]), interpolation=cv2.INTER_NEAREST)
        )

        left = _make_edge_overlay(
            real_bgr, before_fg, before_mask, edge_color_bgr=(220, 40, 220), contour_color_bgr=(255, 100, 255)
        )
        right = _make_edge_overlay(
            real_bgr,
            result.warped_fg_bgr,
            result.warped_mask,
            edge_color_bgr=(255, 255, 0),    # Cyan CAD edges
            contour_color_bgr=(0, 255, 120), # Green part stencil borders
        )

        # Resize panels to fast-loading inspection size before stamping crisp banners
        panel_w = max_preview_width // 2
        panel_h = int(round(left.shape[0] * (panel_w / float(left.shape[1]))))
        left_s = cv2.resize(left, (panel_w, panel_h), interpolation=cv2.INTER_AREA)
        right_s = cv2.resize(right, (panel_w, panel_h), interpolation=cv2.INTER_AREA)

        left_s = _draw_banner(
            left_s,
            [
                f"BEFORE ALIGNMENT | {real_path.name}",
                f"Edge Score: {result.score_before:.3f} | Magenta = Unaligned CAD",
            ],
            bg_color=(50, 20, 60),
        )
        right_s = _draw_banner(
            right_s,
            [
                f"AFTER: {result.method} | [PASS: LOSSLESS INTER_NEAREST]",
                f"Score: {result.score_before:.3f} -> {result.score_after:.3f} | "
                f"Shift: ({dx:+.1f}, {dy:+.1f})px | Scale: {result.estimated_scale:.3f} | Rot: {result.estimated_rotation_deg:+.2f} deg",
            ],
            bg_color=(20, 65, 30),
        )

        divider = np.full((panel_h, 6, 3), 255, dtype=np.uint8)
        composite = np.hstack([left_s, divider, right_s])
        save_path = case_out / f"{real_path.stem}_alignment_verify.png"
        cv2.imwrite(str(save_path), composite)

        rows.append(
            {
                "case": case_dir.name,
                "image": real_path.name,
                "method": result.method,
                "before": result.score_before,
                "after": result.score_after,
                "dx": dx,
                "dy": dy,
                "lossless": True,
                "saved": str(save_path),
            }
        )

    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify CAD-to-Real alignment and lossless mask warping.")
    parser.add_argument(
        "--root",
        type=Path,
        required=True,
        help="Path to extracted AI_sample_CAD folder (runs root Case 1 and TestCase2 if present).",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=REPO_ROOT / "configs" / "default.yaml",
        help="Path to YAML config file.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=REPO_ROOT / "outputs" / "alignment_verify",
        help="Directory to write Before/After overlay PNGs.",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    case_dirs = [args.root]
    tc2 = args.root / "TestCase2"
    if tc2.exists() and (tc2 / "0000.json").exists():
        case_dirs.append(tc2)

    all_rows: list[dict] = []
    for cdir in case_dirs:
        all_rows.extend(verify_case(cdir, cfg, args.out))

    print("\n" + "=" * 88)
    print(f"ALL {len(all_rows)} IMAGES PASSED LOSSLESS INTER_NEAREST MASK VERIFICATION.")
    print(f"Inspect visual overlays in: {args.out.resolve()}")
    print("=" * 88)


if __name__ == "__main__":
    main()