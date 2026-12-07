"""
Signal 2: Prompted Structural Segmentation (SAM 2.1 via Ultralytics + GrabCut fallback).

Prompts SAM 2 on the Real crop using:
  - Positive points on distance-transform peaks strictly inside eroded CAD mask M_i.
  - Negative points distributed around the outer ring R_i (prevents stacked washers
    and nuts from bleeding into one another or into the background plate).
  - Tight bounding box of M_i.

Scores physical presence via IoU and Boundary F1 against the CAD mask M_i.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

logger = logging.getLogger(__name__)

_SAM_CACHE: dict[tuple[str, str], Any] = {}


@dataclass
class SAM2SignalOutput:
    score: float
    iou: float
    boundary_f1: float
    area_ratio: float
    backend_used: str
    pred_mask: np.ndarray  # (H, W) uint8 binary mask (0 or 255)
    pos_points: list[tuple[int, int]]
    neg_points: list[tuple[int, int]]


def _sample_positive_points(part_mask: np.ndarray, max_points: int = 3) -> list[tuple[int, int]]:
    """Sample well-spaced positive prompt points at distance-transform peaks inside M_i."""
    binary = (part_mask > 0).astype(np.uint8)
    if not np.any(binary):
        return []

    dist = cv2.distanceTransform(binary, cv2.DIST_L2, 5)
    max_d = float(dist.max())
    if max_d <= 0:
        ys, xs = np.where(binary > 0)
        return [(int(np.median(xs)), int(np.median(ys)))]

    points: list[tuple[int, int]] = []
    work = dist.copy()
    suppress_r = max(4, int(round(max_d * 0.9)))

    for _ in range(max_points):
        _, peak_val, _, peak_loc = cv2.minMaxLoc(work)
        if peak_val < max_d * 0.45 and len(points) > 0:
            break
        px, py = int(peak_loc[0]), int(peak_loc[1])
        points.append((px, py))
        cv2.circle(work, (px, py), suppress_r, 0.0, -1)

    return points


def _sample_negative_points(
    ring_mask: np.ndarray,
    part_mask: np.ndarray,
    num_points: int = 6,
) -> list[tuple[int, int]]:
    """Sample angularly distributed negative prompt points around the outer ring R_i."""
    ys, xs = np.where(ring_mask > 0)
    if ys.size == 0:
        return []

    pys, pxs = np.where(part_mask > 0)
    cx = float(pxs.mean()) if pxs.size else float(xs.mean())
    cy = float(pys.mean()) if pys.size else float(ys.mean())

    angles = np.arctan2(ys - cy, xs - cx)  # [-pi, pi]
    bin_edges = np.linspace(-np.pi, np.pi, num_points + 1)
    neg_pts: list[tuple[int, int]] = []

    for i in range(num_points):
        in_bin = (angles >= bin_edges[i]) & (angles < bin_edges[i + 1])
        idxs = np.where(in_bin)[0]
        if idxs.size == 0:
            continue
        # Pick the median-radius ring pixel inside this angular sector
        bx, by = xs[idxs], ys[idxs]
        radii = np.hypot(bx - cx, by - cy)
        mid = int(np.argsort(radii)[len(radii) // 2])
        neg_pts.append((int(bx[mid]), int(by[mid])))

    return neg_pts


def _compute_iou_and_boundary_f1(
    pred_mask: np.ndarray,
    gt_mask: np.ndarray,
) -> tuple[float, float, float]:
    """Compute IoU, Boundary F1 (adaptive tolerance), and predicted-to-GT area ratio."""
    p = pred_mask > 0
    g = gt_mask > 0
    g_area = int(g.sum())
    p_area = int(p.sum())
    if g_area == 0 or p_area == 0:
        return 0.0, 0.0, 0.0

    inter = int(np.logical_and(p, g).sum())
    union = int(np.logical_or(p, g).sum())
    iou = float(inter / max(union, 1))
    area_ratio = float(p_area / float(g_area))

    # Extract 1px contours
    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    p_u8 = (p.astype(np.uint8)) * 255
    g_u8 = (g.astype(np.uint8)) * 255
    p_b = cv2.morphologyEx(p_u8, cv2.MORPH_GRADIENT, k3) > 0
    g_b = cv2.morphologyEx(g_u8, cv2.MORPH_GRADIENT, k3) > 0

    if not np.any(p_b) or not np.any(g_b):
        return iou, iou, area_ratio

    # Adaptive boundary tolerance (~3% of part diagonal, clamped to [2, 8] px)
    gy, gx = np.where(g)
    diag = float(np.hypot(gx.max() - gx.min() + 1, gy.max() - gy.min() + 1))
    tol = int(np.clip(round(diag * 0.03), 2, 8))
    k_tol = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * tol + 1, 2 * tol + 1))

    p_b_dil = cv2.dilate((p_b.astype(np.uint8)) * 255, k_tol) > 0
    g_b_dil = cv2.dilate((g_b.astype(np.uint8)) * 255, k_tol) > 0

    precision = float(np.logical_and(p_b, g_b_dil).sum() / max(int(p_b.sum()), 1))
    recall = float(np.logical_and(g_b, p_b_dil).sum() / max(int(g_b.sum()), 1))
    bf1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 1e-6 else 0.0
    return iou, bf1, area_ratio


class SAM2Signal:
    """Prompted SAM 2.1 segmentation signal with zero-crash GrabCut fallback."""

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        cfg = (config or {}).get("detector", {}).get("sam2", {})
        self.backend_pref = str(cfg.get("backend", "auto")).lower()
        self.model_name = str(cfg.get("model_name", "sam2.1_t.pt"))
        self.device_pref = str(cfg.get("device", "auto"))
        self.max_crop_dim = int(cfg.get("max_crop_dim", 512))
        self.num_pos = int(cfg.get("num_pos_points", 3))
        self.num_neg = int(cfg.get("num_neg_points", 6))
        self.iou_weight = float(cfg.get("iou_weight", 0.60))
        self.bf1_weight = float(cfg.get("boundary_f1_weight", 0.40))

        self.backend = "grabcut"
        self.model = None
        self._init_backend()

    def _init_backend(self) -> None:
        if self.backend_pref == "grabcut":
            return

        try:
            import torch
            from ultralytics import SAM

            dev = (
                "cuda"
                if (self.device_pref == "auto" and torch.cuda.is_available())
                else ("cpu" if self.device_pref == "auto" else self.device_pref)
            )
            cache_key = (self.model_name, dev)
            if cache_key not in _SAM_CACHE:
                logger.info("Loading Ultralytics SAM 2 model '%s' on %s...", self.model_name, dev)
                _SAM_CACHE[cache_key] = SAM(self.model_name)
            self.model = _SAM_CACHE[cache_key]
            self.device = dev
            self.backend = "ultralytics_sam2"
        except Exception as exc:
            logger.warning(
                "Ultralytics SAM 2 unavailable (%s). Falling back to GrabCut segmentation. "
                "Install with: pip install ultralytics",
                exc,
            )
            self.backend = "grabcut"

    def _predict_ultralytics(
        self,
        crop_bgr: np.ndarray,
        pos_pts: list[tuple[int, int]],
        neg_pts: list[tuple[int, int]],
        bbox_xyxy: list[int],
    ) -> np.ndarray:
        h, w = crop_bgr.shape[:2]
        pts = [list(p) for p in pos_pts] + [list(p) for p in neg_pts]
        lbls = [1] * len(pos_pts) + [0] * len(neg_pts)

        # Prompt SAM 2 with both points (positive inside M_i, negative on ring R_i) and tight bbox
        results = self.model.predict(
            source=crop_bgr,
            bboxes=[bbox_xyxy],
            points=[pts] if pts else None,
            labels=[lbls] if lbls else None,
            device=self.device,
            verbose=False,
        )
        if not results or results[0].masks is None or len(results[0].masks.data) == 0:
            return np.zeros((h, w), dtype=np.uint8)

        raw_m = results[0].masks.data[0].detach().cpu().numpy()
        mask_u8 = (raw_m > 0.5).astype(np.uint8) * 255
        if mask_u8.shape != (h, w):
            mask_u8 = cv2.resize(mask_u8, (w, h), interpolation=cv2.INTER_NEAREST)
        return mask_u8

    def _predict_grabcut(
        self,
        crop_bgr: np.ndarray,
        part_mask: np.ndarray,
        ring_mask: np.ndarray,
    ) -> np.ndarray:
        """Deterministic seeded GrabCut fallback when SAM 2 is not installed."""
        h, w = crop_bgr.shape[:2]
        gc_mask = np.full((h, w), cv2.GC_PR_BGD, dtype=np.uint8)
        gc_mask[part_mask > 0] = cv2.GC_PR_FGD
        gc_mask[ring_mask > 0] = cv2.GC_BGD

        # Sure foreground at distance-transform core
        dist = cv2.distanceTransform((part_mask > 0).astype(np.uint8), cv2.DIST_L2, 5)
        if float(dist.max()) > 0:
            gc_mask[dist >= float(dist.max()) * 0.65] = cv2.GC_FGD

        if not (np.any((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD)) and np.any(gc_mask == cv2.GC_BGD)):
            return np.zeros((h, w), dtype=np.uint8)

        bgd_model = np.zeros((1, 65), np.float64)
        fgd_model = np.zeros((1, 65), np.float64)
        try:
            cv2.grabCut(crop_bgr, gc_mask, None, bgd_model, fgd_model, 3, cv2.GC_INIT_WITH_MASK)
        except cv2.error:
            return np.zeros((h, w), dtype=np.uint8)

        out = np.where((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
        return out

    def compute(
        self,
        real_crop_bgr: np.ndarray,
        part_mask: np.ndarray,
        ring_mask: np.ndarray,
    ) -> SAM2SignalOutput:
        orig_h, orig_w = part_mask.shape[:2]
        if not np.any(part_mask > 0):
            return SAM2SignalOutput(0.0, 0.0, 0.0, 0.0, self.backend, np.zeros((orig_h, orig_w), dtype=np.uint8), [], [])

        # Downscale huge MACRO crops for speed while keeping SMALL fasteners at native resolution
        longest = max(orig_h, orig_w)
        if longest > self.max_crop_dim:
            sc = self.max_crop_dim / float(longest)
            w_s = max(16, int(round(orig_w * sc)))
            h_s = max(16, int(round(orig_h * sc)))
            crop_s = cv2.resize(real_crop_bgr, (w_s, h_s), interpolation=cv2.INTER_AREA)
            part_s = cv2.resize(part_mask, (w_s, h_s), interpolation=cv2.INTER_NEAREST)
            ring_s = cv2.resize(ring_mask, (w_s, h_s), interpolation=cv2.INTER_NEAREST)
        else:
            sc = 1.0
            crop_s, part_s, ring_s = real_crop_bgr, part_mask, ring_mask

        pos_s = _sample_positive_points(part_s, self.num_pos)
        neg_s = _sample_negative_points(ring_s, part_s, self.num_neg)

        ys, xs = np.where(part_s > 0)
        bbox_s = [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]

        if self.backend == "ultralytics_sam2" and self.model is not None:
            pred_s = self._predict_ultralytics(crop_s, pos_s, neg_s, bbox_s)
        else:
            pred_s = self._predict_grabcut(crop_s, part_s, ring_s)

        pred_mask = (
            cv2.resize(pred_s, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST)
            if sc != 1.0
            else pred_s
        )

        iou, bf1, area_ratio = _compute_iou_and_boundary_f1(pred_mask, part_mask)
        score = float(np.clip(self.iou_weight * iou + self.bf1_weight * bf1, 0.0, 1.0))

        # Rescale prompt coordinates back to native crop coordinates for debug overlay
        inv_sc = 1.0 / sc
        pos_orig = [(int(round(x * inv_sc)), int(round(y * inv_sc))) for x, y in pos_s]
        neg_orig = [(int(round(x * inv_sc)), int(round(y * inv_sc))) for x, y in neg_s]

        return SAM2SignalOutput(
            score=score,
            iou=iou,
            boundary_f1=bf1,
            area_ratio=area_ratio,
            backend_used=self.backend,
            pred_mask=pred_mask,
            pos_points=pos_orig,
            neg_points=neg_orig,
        )