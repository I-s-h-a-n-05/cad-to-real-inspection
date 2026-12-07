"""
Signal 3: Orientation-Aware Structural Edge Agreement with Concentric Shared-Border
Exclusion and Deep-Core Interior Geometry Verification.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

import cv2
import numpy as np


@dataclass
class EdgeSignalOutput:
    score: float
    directional_agreement: float
    border_agreement: float
    internal_agreement: float
    has_rich_interior: bool
    deep_core_edge_px: int
    unshared_border_ratio: float
    grad_energy_ratio: float
    edge_vis_bgr: np.ndarray


class EdgeSignal:
    """Lighting-invariant directional Sobel gradient comparator."""

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        cfg = (config or {}).get("detector", {}).get("edge", {})
        self.max_crop_dim = int(cfg.get("max_crop_dim", 384))
        self.search_radius = int(cfg.get("search_radius_px", 3))
        self.canny_low = int(cfg.get("canny_low", 40))
        self.canny_high = int(cfg.get("canny_high", 120))
        self.grad_energy_weight = float(cfg.get("grad_energy_weight", 0.25))

    @staticmethod
    def _sobel_mag_angle(gray: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        blur = cv2.GaussianBlur(gray, (3, 3), 0.7)
        gx = cv2.Sobel(blur, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(blur, cv2.CV_32F, 0, 1, ksize=3)
        mag = cv2.magnitude(gx, gy)
        ang = np.arctan2(gy, gx)
        return mag, ang

    def _score_edge_pixels(
        self,
        edge_mask: np.ndarray,
        cad_ang: np.ndarray,
        real_mag: np.ndarray,
        real_ang: np.ndarray,
        real_strong: np.ndarray,
        tau_grad: float,
    ) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
        h, w = edge_mask.shape[:2]
        ey, ex = np.where(edge_mask > 0)
        if ey.size == 0:
            return 0.0, ey, ex, np.zeros(0, dtype=np.float32)

        r = max(0, self.search_radius)
        cad_theta = cad_ang[ey, ex]
        best_match = np.zeros(ey.size, dtype=np.float32)

        for dy in range(-r, r + 1):
            ny = np.clip(ey + dy, 0, h - 1)
            for dx in range(-r, r + 1):
                nx = np.clip(ex + dx, 0, w - 1)
                strong = real_strong[ny, nx]
                if not np.any(strong):
                    continue
                orient_sim = np.abs(np.cos(cad_theta - real_ang[ny, nx]))
                mag_conf = np.clip(real_mag[ny, nx] / (tau_grad * 1.8 + 1e-6), 0.0, 1.0)
                cand = np.where(strong, orient_sim * mag_conf, 0.0)
                best_match = np.maximum(best_match, cand.astype(np.float32))

        return float(best_match.mean()), ey, ex, best_match

    def compute(
        self,
        cad_crop_bgr: np.ndarray,
        real_crop_bgr: np.ndarray,
        part_mask: np.ndarray,
        ring_mask: np.ndarray,
        other_nonmacro_mask: Optional[np.ndarray] = None,
    ) -> EdgeSignalOutput:
        orig_h, orig_w = part_mask.shape[:2]
        if not np.any(part_mask > 0):
            return EdgeSignalOutput(
                0.0, 0.0, 0.0, 0.0, False, 0, 1.0, 0.0,
                np.zeros((orig_h, orig_w, 3), dtype=np.uint8),
            )

        longest = max(orig_h, orig_w)
        if longest > self.max_crop_dim:
            sc = self.max_crop_dim / float(longest)
            w_s = max(16, int(round(orig_w * sc)))
            h_s = max(16, int(round(orig_h * sc)))
            cad_s = cv2.resize(cad_crop_bgr, (w_s, h_s), interpolation=cv2.INTER_AREA)
            real_s = cv2.resize(real_crop_bgr, (w_s, h_s), interpolation=cv2.INTER_AREA)
            part_s = cv2.resize(part_mask, (w_s, h_s), interpolation=cv2.INTER_NEAREST)
            ring_s = cv2.resize(ring_mask, (w_s, h_s), interpolation=cv2.INTER_NEAREST)
            other_s = (
                cv2.resize(other_nonmacro_mask, (w_s, h_s), interpolation=cv2.INTER_NEAREST)
                if other_nonmacro_mask is not None
                else None
            )
        else:
            cad_s, real_s, part_s, ring_s, other_s = (
                cad_crop_bgr, real_crop_bgr, part_mask, ring_mask, other_nonmacro_mask,
            )

        h, w = part_s.shape[:2]
        cad_gray = cv2.cvtColor(cad_s, cv2.COLOR_BGR2GRAY)
        real_gray = cv2.createCLAHE(clipLimit=1.8, tileGridSize=(4, 4)).apply(
            cv2.cvtColor(real_s, cv2.COLOR_BGR2GRAY)
        )

        _, cad_ang = self._sobel_mag_angle(cad_gray)
        real_mag, real_ang = self._sobel_mag_angle(real_gray)

        # 1. Outer contour with shared non-MACRO interface exclusion
        k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        k7 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        part_border = cv2.morphologyEx(part_s, cv2.MORPH_GRADIENT, k3)
        total_border_px = int(np.count_nonzero(part_border))

        if other_s is not None and np.any(other_s > 0) and total_border_px > 0:
            other_dil = cv2.dilate((other_s > 0).astype(np.uint8) * 255, k7)
            unshared_border = cv2.bitwise_and(part_border, cv2.bitwise_not(other_dil))
            unshared_ratio = float(np.count_nonzero(unshared_border) / float(total_border_px))
        else:
            unshared_border = part_border
            unshared_ratio = 1.0

        eval_border = unshared_border if unshared_ratio >= 0.25 else part_border

        # 2. Deep-core interior edges (strictly inside outer perimeter & any washer rim)
        dist = cv2.distanceTransform((part_s > 0).astype(np.uint8), cv2.DIST_L2, 5)
        max_rad_s = float(dist.max())
        core_margin = max(7.0, 0.35 * max_rad_s)
        deep_core = ((dist >= core_margin) * 255).astype(np.uint8)

        cad_canny = cv2.Canny(cv2.GaussianBlur(cad_gray, (3, 3), 0.7), self.canny_low, self.canny_high)
        cad_internal = cv2.bitwise_and(cad_canny, deep_core)
        deep_core_edge_px = int(np.count_nonzero(cad_internal))
        has_rich_interior = deep_core_edge_px >= 25

        real_p80 = float(np.percentile(real_mag, 80.0))
        tau_grad = max(18.0, real_p80 * 0.60)
        real_strong = real_mag >= tau_grad

        border_agree, b_ey, b_ex, b_match = self._score_edge_pixels(
            eval_border, cad_ang, real_mag, real_ang, real_strong, tau_grad
        )
        internal_agree, i_ey, i_ex, i_match = self._score_edge_pixels(
            cad_internal, cad_ang, real_mag, real_ang, real_strong, tau_grad
        )

        if has_rich_interior and (unshared_ratio < 0.25 or internal_agree < 0.42):
            directional_agreement = 0.25 * border_agree + 0.75 * internal_agree
        elif has_rich_interior:
            directional_agreement = 0.50 * border_agree + 0.50 * internal_agree
        else:
            directional_agreement = border_agree

        energy_region = deep_core if int(np.count_nonzero(deep_core)) >= 60 else part_s
        part_grad_mean = float(real_mag[energy_region > 0].mean())
        if np.any(ring_s > 0):
            ring_grad_mean = float(real_mag[ring_s > 0].mean())
            grad_ratio = float(np.clip(part_grad_mean / (ring_grad_mean + 20.0), 0.0, 1.0))
        else:
            grad_ratio = float(np.clip(part_grad_mean / 50.0, 0.0, 1.0))

        w_e = self.grad_energy_weight
        score = float(np.clip((1.0 - w_e) * directional_agreement + w_e * grad_ratio, 0.0, 1.0))

        vis = (real_s.astype(np.float32) * 0.55).astype(np.uint8)
        if 0.25 <= unshared_ratio < 0.99:
            shared_only = cv2.bitwise_and(part_border, cv2.bitwise_not(unshared_border))
            vis[shared_only > 0] = (110, 110, 110)

        for ey, ex, m in ((b_ey, b_ex, b_match), (i_ey, i_ex, i_match)):
            if ey.size == 0:
                continue
            matched = m >= 0.45
            vis[ey[~matched], ex[~matched]] = (50, 50, 235)
            vis[ey[matched], ex[matched]] = (80, 235, 110)

        if (h, w) != (orig_h, orig_w):
            vis = cv2.resize(vis, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST)

        return EdgeSignalOutput(
            score=score,
            directional_agreement=float(directional_agreement),
            border_agreement=float(border_agree),
            internal_agreement=float(internal_agree),
            has_rich_interior=has_rich_interior,
            deep_core_edge_px=deep_core_edge_px,
            unshared_border_ratio=float(unshared_ratio),
            grad_energy_ratio=grad_ratio,
            edge_vis_bgr=vis,
        )