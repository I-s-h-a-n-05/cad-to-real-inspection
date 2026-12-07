"""
Cross-domain CAD-to-Real alignment module.

Pipeline:
  1. Build foreground-masked CAD edges + double-angle orientations and Real
     tight Chamfer-Gaussian distance + orientation fields.
  2. Evaluate coarse candidates:
       - Identity baseline (pre-aligned fast path)
       - Direct ECC refinement from Identity
       - Foreground-masked fine-grid Edge-Field Template Search
       - Cross-domain feature matching (LoFTR / CLAHE-SIFT + USAC_MAGSAC) when
         coarse alignment score is below `fast_path_skip_neural_score`
  3. Refine the best coarse candidate via multi-scale gradient-magnitude ECC
     with strict corner-drift & scale guardrails and automatic rollback.
  4. Warp Mask_00_00.bmp strictly with cv2.INTER_NEAREST and assert lossless IDs.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Optional

import cv2
import numpy as np

from src.schema import InspectionCase

logger = logging.getLogger(__name__)


@dataclass
class AlignmentCandidate:
    """Single candidate CAD -> Real homography and its orientation-aware edge score."""

    name: str
    homography: np.ndarray
    score: float
    in_bounds_ratio: float
    inliers: int = 0
    total_matches: int = 0


@dataclass
class AlignmentResult:
    """Complete output of CAD-to-Real alignment at native Real resolution."""

    homography: np.ndarray
    method: str
    score_before: float
    score_after: float
    in_bounds_ratio: float
    estimated_shift_px: tuple[float, float]
    estimated_scale: float
    estimated_rotation_deg: float
    ecc_accepted: bool
    warped_fg_bgr: np.ndarray
    warped_mask: np.ndarray
    candidates: list[AlignmentCandidate] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Geometry & Validation Helpers
# ---------------------------------------------------------------------------

def assert_lossless_mask(orig_mask: np.ndarray, warped_mask: np.ndarray, expected_hw: tuple[int, int]) -> None:
    """Hard runtime invariant ensuring INTER_NEAREST created zero phantom part IDs."""
    if warped_mask.dtype != np.uint8:
        raise AssertionError(f"Warped mask dtype corrupted: {warped_mask.dtype} (expected uint8)")
    if warped_mask.ndim != 2:
        raise AssertionError(f"Warped mask must be 2D single-channel, got shape {warped_mask.shape}")
    if warped_mask.shape != expected_hw:
        raise AssertionError(f"Warped mask shape {warped_mask.shape} != expected {expected_hw}")

    orig_ids = set(int(v) for v in np.unique(orig_mask))
    warped_ids = set(int(v) for v in np.unique(warped_mask))
    phantom_ids = warped_ids - (orig_ids | {0})
    if phantom_ids:
        raise AssertionError(
            f"LOSSY MASK WARP DETECTED! Phantom stencil IDs invented: {sorted(phantom_ids)}"
        )


def rescale_homography(
    h_work: np.ndarray,
    cad_scale_xy: tuple[float, float],
    real_scale_xy: tuple[float, float],
) -> np.ndarray:
    """Convert a downscaled homography back to native pixel coordinates."""
    scx, scy = cad_scale_xy
    srx, sry = real_scale_xy
    s_cad = np.diag([scx, scy, 1.0]).astype(np.float64)
    s_real_inv = np.diag([1.0 / srx, 1.0 / sry, 1.0]).astype(np.float64)
    h_native = s_real_inv @ h_work.astype(np.float64) @ s_cad
    if abs(h_native[2, 2]) > 1e-12:
        h_native /= h_native[2, 2]
    return h_native


def decompose_homography_stats(
    h_mat: np.ndarray,
    fg_mask: np.ndarray,
) -> tuple[tuple[float, float], float, float]:
    """Return ((dx, dy) at CAD foreground centroid, approximate scale, rotation_deg)."""
    ys, xs = np.where(fg_mask > 0)
    if ys.size > 0:
        cx, cy = float(xs.mean()), float(ys.mean())
    else:
        cx, cy = fg_mask.shape[1] / 2.0, fg_mask.shape[0] / 2.0

    pt = np.array([[[cx, cy]]], dtype=np.float64)
    warped_pt = cv2.perspectiveTransform(pt, h_mat)[0, 0]
    dx = float(warped_pt[0] - cx)
    dy = float(warped_pt[1] - cy)

    eps = 10.0
    probe = np.array([[[cx, cy], [cx + eps, cy], [cx, cy + eps]]], dtype=np.float64)
    w_probe = cv2.perspectiveTransform(probe, h_mat)[0]
    vx = (w_probe[1] - w_probe[0]) / eps
    vy = (w_probe[2] - w_probe[0]) / eps
    scale = float(0.5 * (np.linalg.norm(vx) + np.linalg.norm(vy)))
    rot_deg = float(np.degrees(np.arctan2(vx[1], vx[0])))
    return (dx, dy), scale, rot_deg


def is_homography_plausible(
    h_mat: Optional[np.ndarray],
    cad_hw: tuple[int, int],
    real_hw: tuple[int, int],
    min_scale: float = 0.45,
    max_scale: float = 2.20,
    max_perspective_norm: float = 0.0015,
) -> bool:
    """Reject degenerate, flipped, wildly scaled, or severely folded homographies."""
    if h_mat is None or h_mat.shape != (3, 3) or not np.all(np.isfinite(h_mat)):
        return False
    if abs(h_mat[2, 2]) < 1e-9:
        return False

    h = h_mat / h_mat[2, 2]
    det_upper = float(np.linalg.det(h[:2, :2]))
    if det_upper <= 0.0:
        return False

    scale_est = float(np.sqrt(det_upper))
    if not (min_scale <= scale_est <= max_scale):
        return False

    persp_norm = float(np.hypot(h[2, 0], h[2, 1]))
    if persp_norm > max_perspective_norm:
        return False

    ch, cw = cad_hw
    corners = np.array([[[0, 0], [cw, 0], [cw, ch], [0, ch]]], dtype=np.float64)
    warped = cv2.perspectiveTransform(corners, h)[0]
    if not np.all(np.isfinite(warped)):
        return False

    crosses = []
    for i in range(4):
        p0, p1, p2 = warped[i], warped[(i + 1) % 4], warped[(i + 2) % 4]
        v1, v2 = p1 - p0, p2 - p1
        crosses.append(float(v1[0] * v2[1] - v1[1] * v2[0]))
    if not (all(c > 0 for c in crosses) or all(c < 0 for c in crosses)):
        return False

    rh, rw = real_hw
    if warped[:, 0].max() < 0 or warped[:, 0].min() > rw:
        return False
    if warped[:, 1].max() < 0 or warped[:, 1].min() > rh:
        return False
    return True


# ---------------------------------------------------------------------------
# Orientation-Aware Edge Extraction & Tight Chamfer Scoring
# ---------------------------------------------------------------------------

def _resize_to_max_dim(img: np.ndarray, max_dim: int, interp: int) -> tuple[np.ndarray, tuple[float, float]]:
    h, w = img.shape[:2]
    longest = max(h, w)
    if longest <= max_dim:
        return img.copy(), (1.0, 1.0)
    scale = max_dim / float(longest)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    resized = cv2.resize(img, (new_w, new_h), interpolation=interp)
    return resized, (new_w / float(w), new_h / float(h))


def _clahe_gray(bgr: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    return clahe.apply(gray)


def _compute_double_angle_field(gray: np.ndarray, smooth_sigma: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute polarity-invariant double-angle gradient orientation (cos(2*theta), sin(2*theta)).
    Opposite-sign edges along thin lines add constructively instead of canceling.
    """
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag2 = gx * gx + gy * gy + 1e-6
    mag = np.sqrt(mag2)

    c2 = (gx * gx - gy * gy) / mag2
    s2 = (2.0 * gx * gy) / mag2

    if smooth_sigma > 0.0:
        wc2 = cv2.GaussianBlur(c2 * mag, (0, 0), smooth_sigma)
        ws2 = cv2.GaussianBlur(s2 * mag, (0, 0), smooth_sigma)
        norm = np.sqrt(wc2 * wc2 + ws2 * ws2) + 1e-6
        return (wc2 / norm).astype(np.float32), (ws2 / norm).astype(np.float32)

    return c2.astype(np.float32), s2.astype(np.float32)


def _compute_cad_edges_and_orient(
    fg_bgr: np.ndarray,
    fg_mask: np.ndarray,
    low: int,
    high: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract CAD foreground edges and their polarity-invariant double-angle orientations."""
    gray = cv2.cvtColor(fg_bgr, cv2.COLOR_BGR2GRAY)
    gray_masked = np.where(fg_mask > 0, gray, 0).astype(np.uint8)
    blurred = cv2.GaussianBlur(gray_masked, (3, 3), 0.8)
    canny = cv2.Canny(blurred, low, high)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    fg_dilated = cv2.dilate(fg_mask, kernel, iterations=1)
    fg_boundary = cv2.morphologyEx(fg_mask, cv2.MORPH_GRADIENT, kernel)

    edges = cv2.bitwise_or(cv2.bitwise_and(canny, fg_dilated), fg_boundary)
    cad_c2, cad_s2 = _compute_double_angle_field(blurred, smooth_sigma=0.0)
    return edges, cad_c2, cad_s2


def _compute_real_edge_and_orient_fields(
    real_bgr: np.ndarray,
    low: int,
    high: int,
    sigma: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute Real Canny edges, tight Chamfer-Gaussian field, and smoothed double-angle field."""
    gray = _clahe_gray(real_bgr)
    blurred = cv2.GaussianBlur(gray, (3, 3), 0.8)
    edges = cv2.Canny(blurred, low, high)

    inv_edges = np.where(edges > 0, 0, 255).astype(np.uint8)
    dist = cv2.distanceTransform(inv_edges, cv2.DIST_L2, 5)
    field_map = np.exp(-0.5 * (dist / max(sigma, 1e-3)) ** 2).astype(np.float32)

    real_c2, real_s2 = _compute_double_angle_field(blurred, smooth_sigma=max(1.5, sigma))
    return edges, field_map, real_c2, real_s2


def _compute_grad_magnitude(bgr: np.ndarray, mask: Optional[np.ndarray], blur_ksize: int) -> np.ndarray:
    """Domain-invariant normalized Sobel gradient magnitude for ECC refinement."""
    if mask is not None:
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        gray = np.where(mask > 0, gray, 0).astype(np.uint8)
    else:
        gray = _clahe_gray(bgr)

    k = blur_ksize if blur_ksize % 2 == 1 else blur_ksize + 1
    if k >= 3:
        gray = cv2.GaussianBlur(gray, (k, k), 0)

    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy)

    if mask is not None:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        fg_dil = cv2.dilate(mask, kernel, iterations=2)
        mag = np.where(fg_dil > 0, mag, 0.0)

    p99 = float(np.percentile(mag, 99.0))
    if p99 > 1e-6:
        mag = np.clip(mag / p99, 0.0, 1.0)
    return mag.astype(np.float32)


def score_alignment(
    h_native: np.ndarray,
    cad_edges_eval: np.ndarray,
    cad_c2_eval: np.ndarray,
    cad_s2_eval: np.ndarray,
    cad_fg_eval: np.ndarray,
    real_edge_field_eval: np.ndarray,
    real_c2_eval: np.ndarray,
    real_s2_eval: np.ndarray,
    cad_eval_scale: tuple[float, float],
    real_eval_scale: tuple[float, float],
    orientation_weight: float = 0.65,
) -> tuple[float, float]:
    """
    Orientation-aware Chamfer-Gaussian edge score in [0, 1].
    Rewards CAD edges that land closely ON real edges with matching tangent direction.
    """
    scx, scy = cad_eval_scale
    srx, sry = real_eval_scale
    s_cad_inv = np.diag([1.0 / scx, 1.0 / scy, 1.0]).astype(np.float64)
    s_real = np.diag([srx, sry, 1.0]).astype(np.float64)
    h_eval = s_real @ h_native @ s_cad_inv

    rh, rw = real_edge_field_eval.shape[:2]

    ey, ex = np.where(cad_edges_eval > 0)
    if ey.size == 0:
        return 0.0, 0.0

    pts = np.stack([ex.astype(np.float64), ey.astype(np.float64)], axis=1).reshape(-1, 1, 2)
    warped = cv2.perspectiveTransform(pts, h_eval).reshape(-1, 2)
    wx = np.round(warped[:, 0]).astype(np.int32)
    wy = np.round(warped[:, 1]).astype(np.int32)
    valid = (wx >= 0) & (wx < rw) & (wy >= 0) & (wy < rh)

    in_bounds_ratio = float(valid.mean())
    if in_bounds_ratio < 0.05:
        return 0.0, in_bounds_ratio

    # Rotate CAD double-angle edge normals by H_eval's rotation angle
    rot_rad = float(np.arctan2(h_eval[1, 0], h_eval[0, 0]))
    cos2phi = float(np.cos(2.0 * rot_rad))
    sin2phi = float(np.sin(2.0 * rot_rad))

    c2_v = cad_c2_eval[ey[valid], ex[valid]]
    s2_v = cad_s2_eval[ey[valid], ex[valid]]
    rc2_rot = c2_v * cos2phi - s2_v * sin2phi
    rs2_rot = s2_v * cos2phi + c2_v * sin2phi

    real_c2_v = real_c2_eval[wy[valid], wx[valid]]
    real_s2_v = real_s2_eval[wy[valid], wx[valid]]
    cos2_dtheta = np.clip(0.5 * (1.0 + rc2_rot * real_c2_v + rs2_rot * real_s2_v), 0.0, 1.0)

    dist_sim = real_edge_field_eval[wy[valid], wx[valid]]
    orient_factor = (1.0 - orientation_weight) + orientation_weight * cos2_dtheta

    vals = np.zeros(ey.size, dtype=np.float32)
    vals[valid] = dist_sim * orient_factor
    mean_score = float(vals.mean())

    fg_total = int(np.count_nonzero(cad_fg_eval))
    if fg_total > 0:
        warped_fg = cv2.warpPerspective(
            cad_fg_eval, h_eval, (rw, rh), flags=cv2.INTER_NEAREST, borderValue=0
        )
        fg_in_ratio = min(1.0, float(np.count_nonzero(warped_fg)) / float(fg_total))
        in_bounds_ratio = min(in_bounds_ratio, fg_in_ratio)

    return mean_score, in_bounds_ratio


# ---------------------------------------------------------------------------
# Candidate Generator 1: Foreground-Masked Edge-Field Template Search
# ---------------------------------------------------------------------------

def _candidate_template_search(
    fg_bgr: np.ndarray,
    fg_mask: np.ndarray,
    real_bgr: np.ndarray,
    cfg: dict[str, Any],
) -> Optional[np.ndarray]:
    """Multi-scale, multi-angle foreground-masked edge correlation via matchTemplate."""
    t_cfg = cfg.get("template_search", {})
    if not t_cfg.get("enabled", True):
        return None

    scale_f = float(t_cfg.get("scale_factor", 0.25))
    scales = [float(s) for s in t_cfg.get("scale_candidates", [0.98, 0.99, 1.00, 1.01, 1.02])]
    angles = [float(a) for a in t_cfg.get("angle_candidates_deg", [-4.0, -2.0, 0.0, 2.0, 4.0])]
    sigma = float(t_cfg.get("edge_blur_sigma", 2.0))
    pad_frac = float(t_cfg.get("pad_fraction", 0.12))

    sc_cfg = cfg.get("scoring", {})
    c_low = int(sc_cfg.get("canny_low", 40))
    c_high = int(sc_cfg.get("canny_high", 120))

    ch, cw = fg_bgr.shape[:2]
    rh, rw = real_bgr.shape[:2]
    cad_w, cad_h = max(32, int(round(cw * scale_f))), max(32, int(round(ch * scale_f)))
    real_w, real_h = max(32, int(round(rw * scale_f))), max(32, int(round(rh * scale_f)))

    fg_s = cv2.resize(fg_bgr, (cad_w, cad_h), interpolation=cv2.INTER_AREA)
    mask_s = cv2.resize(fg_mask, (cad_w, cad_h), interpolation=cv2.INTER_NEAREST)
    real_s = cv2.resize(real_bgr, (real_w, real_h), interpolation=cv2.INTER_AREA)

    cad_edges, _, _ = _compute_cad_edges_and_orient(fg_s, mask_s, c_low, c_high)
    cad_field = cv2.GaussianBlur(cad_edges.astype(np.float32), (0, 0), sigma)
    _, real_field, _, _ = _compute_real_edge_and_orient_fields(real_s, c_low, c_high, sigma)

    ys, xs = np.where(mask_s > 0)
    if ys.size == 0:
        return None
    x0, x1 = int(xs.min()), int(xs.max())
    y0, y1 = int(ys.min()), int(ys.max())
    crop = cad_field[y0 : y1 + 1, x0 : x1 + 1]
    crop_h, crop_w = crop.shape[:2]

    pad_x = max(16, int(round(real_w * pad_frac)))
    pad_y = max(16, int(round(real_h * pad_frac)))
    real_padded = cv2.copyMakeBorder(
        real_field, pad_y, pad_y, pad_x, pad_x, cv2.BORDER_CONSTANT, value=0.0
    )

    best_val = -1.0
    best_h_work: Optional[np.ndarray] = None

    for sc in scales:
        for ang in angles:
            cx_c, cy_c = crop_w / 2.0, crop_h / 2.0
            m_rot = cv2.getRotationMatrix2D((cx_c, cy_c), ang, sc)
            cos_a, sin_a = abs(m_rot[0, 0]), abs(m_rot[0, 1])
            new_w = max(8, int(np.ceil(crop_h * sin_a + crop_w * cos_a)))
            new_h = max(8, int(np.ceil(crop_h * cos_a + crop_w * sin_a)))
            m_rot[0, 2] += (new_w / 2.0) - cx_c
            m_rot[1, 2] += (new_h / 2.0) - cy_c

            if new_h >= real_padded.shape[0] or new_w >= real_padded.shape[1]:
                continue

            tmpl = cv2.warpAffine(crop, m_rot, (new_w, new_h), flags=cv2.INTER_LINEAR, borderValue=0.0)
            if float(tmpl.std()) < 1e-5:
                continue

            res = cv2.matchTemplate(real_padded, tmpl, cv2.TM_CCOEFF_NORMED)
            _, max_val, _, max_loc = cv2.minMaxLoc(res)
            if max_val > best_val:
                best_val = float(max_val)
                mx, my = max_loc

                t_crop = np.array([[1.0, 0.0, -float(x0)], [0.0, 1.0, -float(y0)], [0.0, 0.0, 1.0]])
                m_rot_3 = np.vstack([m_rot, [0.0, 0.0, 1.0]])
                t_match = np.array(
                    [[1.0, 0.0, float(mx - pad_x)], [0.0, 1.0, float(my - pad_y)], [0.0, 0.0, 1.0]]
                )
                best_h_work = t_match @ m_rot_3 @ t_crop

    if best_h_work is None:
        return None

    return rescale_homography(
        best_h_work,
        cad_scale_xy=(cad_w / float(cw), cad_h / float(ch)),
        real_scale_xy=(real_w / float(rw), real_h / float(rh)),
    )


# ---------------------------------------------------------------------------
# Candidate Generator 2: Cross-Domain Feature Matching (LoFTR / SIFT)
# ---------------------------------------------------------------------------

def _estimate_magsac_homography(
    pts_cad: np.ndarray,
    pts_real: np.ndarray,
    fm_cfg: dict[str, Any],
) -> tuple[Optional[np.ndarray], int]:
    min_inliers = int(fm_cfg.get("min_inliers", 15))
    if len(pts_cad) < min_inliers:
        return None, 0

    reproj = float(fm_cfg.get("ransac_reproj_threshold", 4.0))
    conf = float(fm_cfg.get("ransac_confidence", 0.999))
    max_iters = int(fm_cfg.get("ransac_max_iters", 5000))

    method = getattr(cv2, "USAC_MAGSAC", cv2.RANSAC)
    h_mat, inlier_mask = cv2.findHomography(
        pts_cad.reshape(-1, 1, 2).astype(np.float32),
        pts_real.reshape(-1, 1, 2).astype(np.float32),
        method=method,
        ransacReprojThreshold=reproj,
        maxIters=max_iters,
        confidence=conf,
    )
    if h_mat is None or inlier_mask is None:
        return None, 0
    inliers = int(inlier_mask.sum())
    if inliers < min_inliers:
        return None, inliers
    return h_mat.astype(np.float64), inliers


def _candidate_loftr(
    fg_bgr: np.ndarray,
    fg_mask: np.ndarray,
    real_bgr: np.ndarray,
    cfg: dict[str, Any],
) -> tuple[Optional[np.ndarray], int, int]:
    """Optional neural cross-domain matcher via kornia.feature.LoFTR."""
    try:
        import torch
        from kornia.feature import LoFTR
    except ImportError:
        return None, 0, 0

    fm_cfg = cfg.get("feature_matching", {})
    max_dim = int(cfg.get("working_max_dim", 1024))
    dev_cfg = str(fm_cfg.get("device", "auto"))
    device = torch.device(
        "cuda" if (dev_cfg == "auto" and torch.cuda.is_available()) else ("cpu" if dev_cfg == "auto" else dev_cfg)
    )

    fg_w, cad_scale = _resize_to_max_dim(fg_bgr, max_dim, cv2.INTER_AREA)
    mask_w = cv2.resize(fg_mask, (fg_w.shape[1], fg_w.shape[0]), interpolation=cv2.INTER_NEAREST)
    real_w, real_scale = _resize_to_max_dim(real_bgr, max_dim, cv2.INTER_AREA)

    def _pad8(gray: np.ndarray) -> np.ndarray:
        h, w = gray.shape
        return cv2.copyMakeBorder(gray, 0, (8 - h % 8) % 8, 0, (8 - w % 8) % 8, cv2.BORDER_CONSTANT, value=0)

    fg_gray = _pad8(cv2.cvtColor(fg_w, cv2.COLOR_BGR2GRAY))
    real_gray = _pad8(_clahe_gray(real_w))

    t0 = torch.from_numpy(fg_gray)[None, None].float().to(device) / 255.0
    t1 = torch.from_numpy(real_gray)[None, None].float().to(device) / 255.0

    matcher = LoFTR(pretrained=str(fm_cfg.get("loftr_pretrained", "outdoor"))).to(device).eval()
    with torch.inference_mode():
        corresp = matcher({"image0": t0, "image1": t1})

    mkpts0 = corresp["keypoints0"].detach().cpu().numpy()
    mkpts1 = corresp["keypoints1"].detach().cpu().numpy()
    conf = corresp["confidence"].detach().cpu().numpy()

    mh, mw = mask_w.shape
    keep = conf >= 0.4
    mkpts0, mkpts1 = mkpts0[keep], mkpts1[keep]
    if len(mkpts0) == 0:
        return None, 0, 0

    ix = np.clip(np.round(mkpts0[:, 0]).astype(int), 0, mw - 1)
    iy = np.clip(np.round(mkpts0[:, 1]).astype(int), 0, mh - 1)
    in_fg = mask_w[iy, ix] > 0
    mkpts0, mkpts1 = mkpts0[in_fg], mkpts1[in_fg]

    h_work, inliers = _estimate_magsac_homography(mkpts0, mkpts1, fm_cfg)
    if h_work is None:
        return None, inliers, len(mkpts0)

    return rescale_homography(h_work, cad_scale, real_scale), inliers, len(mkpts0)


def _candidate_sift(
    fg_bgr: np.ndarray,
    fg_mask: np.ndarray,
    real_bgr: np.ndarray,
    cfg: dict[str, Any],
) -> tuple[Optional[np.ndarray], int, int]:
    """CLAHE-SIFT + Lowe Ratio + USAC_MAGSAC homography."""
    fm_cfg = cfg.get("feature_matching", {})
    max_dim = int(cfg.get("working_max_dim", 1024))
    n_feat = int(fm_cfg.get("sift_max_features", 4000))
    lowe = float(fm_cfg.get("lowe_ratio", 0.78))

    fg_w, cad_scale = _resize_to_max_dim(fg_bgr, max_dim, cv2.INTER_AREA)
    mask_w = cv2.resize(fg_mask, (fg_w.shape[1], fg_w.shape[0]), interpolation=cv2.INTER_NEAREST)
    real_w, real_scale = _resize_to_max_dim(real_bgr, max_dim, cv2.INTER_AREA)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    mask_dil = cv2.dilate(mask_w, kernel, iterations=1)

    sift = cv2.SIFT_create(nfeatures=n_feat)
    kp0, des0 = sift.detectAndCompute(_clahe_gray(fg_w), mask_dil)
    kp1, des1 = sift.detectAndCompute(_clahe_gray(real_w), None)
    if des0 is None or des1 is None or len(kp0) < 10 or len(kp1) < 10:
        return None, 0, 0

    knn = cv2.BFMatcher(cv2.NORM_L2).knnMatch(des0, des1, k=2)
    good = [m for pair in knn if len(pair) == 2 for m, n in [pair] if m.distance < lowe * n.distance]
    if len(good) < int(fm_cfg.get("min_inliers", 15)):
        return None, 0, len(good)

    pts0 = np.float32([kp0[m.queryIdx].pt for m in good])
    pts1 = np.float32([kp1[m.trainIdx].pt for m in good])
    h_work, inliers = _estimate_magsac_homography(pts0, pts1, fm_cfg)
    if h_work is None:
        return None, inliers, len(good)

    return rescale_homography(h_work, cad_scale, real_scale), inliers, len(good)


# ---------------------------------------------------------------------------
# Stage 2: Multi-Scale Gradient-Magnitude ECC Refinement
# ---------------------------------------------------------------------------

def _refine_with_ecc(
    h_init_native: np.ndarray,
    fg_bgr: np.ndarray,
    fg_mask: np.ndarray,
    real_bgr: np.ndarray,
    cfg: dict[str, Any],
) -> Optional[np.ndarray]:
    """Coarse-to-fine ECC refinement on Sobel gradient magnitudes with scale & drift guardrails."""
    ecc_cfg = cfg.get("ecc_refinement", {})
    if not ecc_cfg.get("enabled", True):
        return None

    motion_name = str(ecc_cfg.get("motion_model", "euclidean")).lower()
    motion_map = {
        "translation": cv2.MOTION_TRANSLATION,
        "euclidean": cv2.MOTION_EUCLIDEAN,
        "affine": cv2.MOTION_AFFINE,
        "homography": cv2.MOTION_HOMOGRAPHY,
    }
    motion_type = motion_map.get(motion_name, cv2.MOTION_EUCLIDEAN)
    pyramid_scales = sorted([float(s) for s in ecc_cfg.get("pyramid_scales", [0.125, 0.25, 0.5])])
    max_iters = int(ecc_cfg.get("max_iterations", 150))
    eps = float(ecc_cfg.get("epsilon", 1e-5))
    blur_k = int(ecc_cfg.get("grad_blur_ksize", 5))
    max_drift = float(ecc_cfg.get("max_corner_drift_px", 30.0))
    min_sc_ratio = float(ecc_cfg.get("min_scale_ratio", 0.97))
    max_sc_ratio = float(ecc_cfg.get("max_scale_ratio", 1.03))

    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, max_iters, eps)
    ch, cw = fg_bgr.shape[:2]
    rh, rw = real_bgr.shape[:2]

    h_curr = h_init_native.copy()
    _, init_scale, _ = decompose_homography_stats(h_init_native, fg_mask)

    ys, xs = np.where(fg_mask > 0)
    if ys.size > 0:
        x0, x1, y0, y1 = float(xs.min()), float(xs.max()), float(ys.min()), float(ys.max())
    else:
        x0, x1, y0, y1 = 0.0, float(cw), 0.0, float(ch)
    fg_corners = np.array([[[x0, y0], [x1, y0], [x1, y1], [x0, y1]]], dtype=np.float64)
    init_corners_real = cv2.perspectiveTransform(fg_corners, h_init_native)[0]

    for sc in pyramid_scales:
        cad_w, cad_h = max(32, int(round(cw * sc))), max(32, int(round(ch * sc)))
        real_w, real_h = max(32, int(round(rw * sc))), max(32, int(round(rh * sc)))
        cad_sc_xy = (cad_w / float(cw), cad_h / float(ch))
        real_sc_xy = (real_w / float(rw), real_h / float(rh))

        fg_s = cv2.resize(fg_bgr, (cad_w, cad_h), interpolation=cv2.INTER_AREA)
        mask_s = cv2.resize(fg_mask, (cad_w, cad_h), interpolation=cv2.INTER_NEAREST)
        real_s = cv2.resize(real_bgr, (real_w, real_h), interpolation=cv2.INTER_AREA)

        cad_grad = _compute_grad_magnitude(fg_s, mask_s, blur_k)
        real_grad = _compute_grad_magnitude(real_s, None, blur_k)

        s_cad_inv = np.diag([1.0 / cad_sc_xy[0], 1.0 / cad_sc_xy[1], 1.0])
        s_real = np.diag([real_sc_xy[0], real_sc_xy[1], 1.0])
        h_level = s_real @ h_curr @ s_cad_inv
        h_level /= h_level[2, 2]

        if motion_type == cv2.MOTION_HOMOGRAPHY:
            warp_mat = h_level.astype(np.float32)
        elif motion_type == cv2.MOTION_EUCLIDEAN:
            # Project upper 2x2 to closest pure rotation for OpenCV MOTION_EUCLIDEAN stability
            theta = float(np.arctan2(h_level[1, 0], h_level[0, 0]))
            warp_mat = np.array(
                [
                    [np.cos(theta), -np.sin(theta), h_level[0, 2]],
                    [np.sin(theta), np.cos(theta), h_level[1, 2]],
                ],
                dtype=np.float32,
            )
        else:
            warp_mat = h_level[:2, :].astype(np.float32)

        try:
            _, warp_refined = cv2.findTransformECC(
                templateImage=cad_grad,
                inputImage=real_grad,
                warpMatrix=warp_mat,
                motionType=motion_type,
                criteria=criteria,
                inputMask=None,
                gaussFiltSize=5,
            )
        except cv2.error:
            continue

        h_work_ref = (
            warp_refined.astype(np.float64)
            if motion_type == cv2.MOTION_HOMOGRAPHY
            else np.vstack([warp_refined.astype(np.float64), [0.0, 0.0, 1.0]])
        )

        h_cand_native = rescale_homography(h_work_ref, cad_sc_xy, real_sc_xy)
        if not is_homography_plausible(h_cand_native, (ch, cw), (rh, rw)):
            continue

        _, cand_scale, _ = decompose_homography_stats(h_cand_native, fg_mask)
        sc_ratio = cand_scale / max(init_scale, 1e-6)
        if not (min_sc_ratio <= sc_ratio <= max_sc_ratio):
            continue

        cand_corners = cv2.perspectiveTransform(fg_corners, h_cand_native)[0]
        if float(np.linalg.norm(cand_corners - init_corners_real, axis=1).max()) > max_drift:
            continue

        h_curr = h_cand_native

    return h_curr


# ---------------------------------------------------------------------------
# Public API: Align & Lossless Warp
# ---------------------------------------------------------------------------

def warp_cad_and_mask(
    fg_bgr: np.ndarray,
    stencil_mask: np.ndarray,
    homography: np.ndarray,
    target_hw: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray]:
    """Warp FG_00 (INTER_LINEAR) and Mask_00_00 (strict INTER_NEAREST) with lossless assertion."""
    target_h, target_w = target_hw
    warped_fg = cv2.warpPerspective(
        fg_bgr,
        homography,
        (target_w, target_h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )
    warped_mask = cv2.warpPerspective(
        stencil_mask,
        homography,
        (target_w, target_h),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    assert_lossless_mask(stencil_mask, warped_mask, expected_hw=(target_h, target_w))
    return warped_fg, warped_mask


def align_cad_to_real(
    case: InspectionCase,
    real_bgr: np.ndarray,
    config: Optional[dict[str, Any]] = None,
) -> AlignmentResult:
    """Estimate optimal CAD -> Real homography and return lossless aligned FG & Mask."""
    cfg = (config or {}).get("alignment", {})
    sc_cfg = cfg.get("scoring", {})
    fm_cfg = cfg.get("feature_matching", {})

    eval_max_dim = int(sc_cfg.get("eval_max_dim", 1024))
    c_low = int(sc_cfg.get("canny_low", 40))
    c_high = int(sc_cfg.get("canny_high", 120))
    dist_sigma = float(sc_cfg.get("distance_sigma_px", 2.0))
    orient_w = float(sc_cfg.get("orientation_weight", 0.65))
    min_in_bounds = float(sc_cfg.get("min_fg_in_bounds_ratio", 0.50))
    min_delta = float(sc_cfg.get("min_improvement_delta", 0.005))
    fast_skip_score = float(cfg.get("fast_path_skip_neural_score", 0.55))

    fg_mask = case.get_foreground_mask()
    cad_hw = case.fg_bgr.shape[:2]
    real_hw = real_bgr.shape[:2]

    fg_eval, cad_eval_scale = _resize_to_max_dim(case.fg_bgr, eval_max_dim, cv2.INTER_AREA)
    fg_mask_eval = cv2.resize(fg_mask, (fg_eval.shape[1], fg_eval.shape[0]), interpolation=cv2.INTER_NEAREST)
    real_eval, real_eval_scale = _resize_to_max_dim(real_bgr, eval_max_dim, cv2.INTER_AREA)

    cad_edges_eval, cad_c2_eval, cad_s2_eval = _compute_cad_edges_and_orient(
        fg_eval, fg_mask_eval, c_low, c_high
    )
    _, real_edge_field_eval, real_c2_eval, real_s2_eval = _compute_real_edge_and_orient_fields(
        real_eval, c_low, c_high, dist_sigma
    )

    def _eval_h(h_mat: np.ndarray) -> tuple[float, float]:
        return score_alignment(
            h_mat,
            cad_edges_eval,
            cad_c2_eval,
            cad_s2_eval,
            fg_mask_eval,
            real_edge_field_eval,
            real_c2_eval,
            real_s2_eval,
            cad_eval_scale,
            real_eval_scale,
            orientation_weight=orient_w,
        )

    candidates: list[AlignmentCandidate] = []
    ecc_model = str(cfg.get("ecc_refinement", {}).get("motion_model", "euclidean"))

    # 1. Identity baseline
    h_identity = np.diag([real_hw[1] / float(cad_hw[1]), real_hw[0] / float(cad_hw[0]), 1.0])
    score_before, in_b_before = _eval_h(h_identity)
    candidates.append(
        AlignmentCandidate("identity", h_identity, score_before, in_b_before)
    )

    # 2. Direct ECC from Identity (captures exact sub-pixel alignment on near-aligned cameras)
    h_id_ecc = _refine_with_ecc(h_identity, case.fg_bgr, fg_mask, real_bgr, cfg)
    if h_id_ecc is not None:
        sc_ie, ib_ie = _eval_h(h_id_ecc)
        candidates.append(
            AlignmentCandidate(f"identity+ecc_{ecc_model}", h_id_ecc, sc_ie, ib_ie)
        )

    # 3. Fine-grid Foreground-Masked Edge Template Search (+ ECC refinement)
    h_tmpl = _candidate_template_search(case.fg_bgr, fg_mask, real_bgr, cfg)
    if is_homography_plausible(
        h_tmpl,
        cad_hw,
        real_hw,
        min_scale=float(fm_cfg.get("min_scale_change", 0.45)),
        max_scale=float(fm_cfg.get("max_scale_change", 2.20)),
        max_perspective_norm=float(fm_cfg.get("max_perspective_norm", 0.0015)),
    ):
        sc_t, ib_t = _eval_h(h_tmpl)
        candidates.append(AlignmentCandidate("template_search", h_tmpl, sc_t, ib_t))

        h_t_ecc = _refine_with_ecc(h_tmpl, case.fg_bgr, fg_mask, real_bgr, cfg)
        if h_t_ecc is not None:
            sc_te, ib_te = _eval_h(h_t_ecc)
            candidates.append(
                AlignmentCandidate(f"template_search+ecc_{ecc_model}", h_t_ecc, sc_te, ib_te)
            )

    best_so_far = max(
        (c for c in candidates if c.in_bounds_ratio >= min_in_bounds),
        key=lambda c: c.score,
        default=candidates[0],
    )

    # 4. Feature matching (LoFTR / SIFT) only if coarse alignment didn't already lock strongly
    fm_method = str(fm_cfg.get("method", "auto")).lower()
    if best_so_far.score < fast_skip_score and fm_method != "none":
        if fm_method in {"auto", "sift"}:
            h_sift, inl, tot = _candidate_sift(case.fg_bgr, fg_mask, real_bgr, cfg)
            if is_homography_plausible(h_sift, cad_hw, real_hw):
                sc_s, ib_s = _eval_h(h_sift)
                candidates.append(AlignmentCandidate("sift_magsac", h_sift, sc_s, ib_s, inl, tot))

        if fm_method in {"auto", "loftr"}:
            h_loftr, inl, tot = _candidate_loftr(case.fg_bgr, fg_mask, real_bgr, cfg)
            if is_homography_plausible(h_loftr, cad_hw, real_hw):
                sc_l, ib_l = _eval_h(h_loftr)
                candidates.append(AlignmentCandidate("loftr_magsac", h_loftr, sc_l, ib_l, inl, tot))
                h_l_ecc = _refine_with_ecc(h_loftr, case.fg_bgr, fg_mask, real_bgr, cfg)
                if h_l_ecc is not None:
                    sc_le, ib_le = _eval_h(h_l_ecc)
                    candidates.append(
                        AlignmentCandidate(f"loftr+ecc_{ecc_model}", h_l_ecc, sc_le, ib_le, inl, tot)
                    )

    # Select winner; keep identity unless a candidate improves by at least min_improvement_delta
    valid_cands = [c for c in candidates if c.in_bounds_ratio >= min_in_bounds]
    winner = max(valid_cands, key=lambda c: c.score) if valid_cands else candidates[0]
    if winner.name != "identity" and winner.score < score_before + min_delta:
        winner = candidates[0]

    warped_fg, warped_mask = warp_cad_and_mask(case.fg_bgr, case.mask, winner.homography, target_hw=real_hw)
    shift_xy, scale_est, rot_deg = decompose_homography_stats(winner.homography, fg_mask)

    return AlignmentResult(
        homography=winner.homography,
        method=winner.name,
        score_before=score_before,
        score_after=winner.score,
        in_bounds_ratio=winner.in_bounds_ratio,
        estimated_shift_px=shift_xy,
        estimated_scale=scale_est,
        estimated_rotation_deg=rot_deg,
        ecc_accepted="ecc_" in winner.name,
        warped_fg_bgr=warped_fg,
        warped_mask=warped_mask,
        candidates=candidates,
    )