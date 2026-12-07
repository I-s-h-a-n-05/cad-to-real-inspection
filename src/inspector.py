"""
Multi-Signal Zero-Shot Presence Inspector & State Machine.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional

import cv2
import numpy as np

from src.alignment import AlignmentResult
from src.schema import BoundingBox, InspectionCase, PartSpec, PartTier, recompute_parts_for_mask
from src.signals.dinov2_signal import DINOv2Signal, DINOv2SignalOutput
from src.signals.edge_signal import EdgeSignal, EdgeSignalOutput
from src.signals.sam2_signal import SAM2Signal, SAM2SignalOutput

logger = logging.getLogger(__name__)


class PartStatus(str, Enum):
    PRESENT = "PRESENT"
    ABSENT = "ABSENT"
    UNCERTAIN = "UNCERTAIN"
    OCCLUDED_IN_VIEW = "OCCLUDED_IN_VIEW"


@dataclass
class PartInspectionResult:
    stencil_value: int
    name: str
    node_id: int
    tier: PartTier
    status: PartStatus
    confidence: float
    visible_pixels: int
    cleaned_pixels: int
    max_inscribed_radius_px: float
    reason: str
    bbox_xyxy: Optional[tuple[int, int, int, int]]
    crop_box_xyxy: Optional[tuple[int, int, int, int]]
    score_dinov2: Optional[float] = None
    score_sam2: Optional[float] = None
    score_edge: Optional[float] = None
    diagnostics: dict[str, Any] = field(default_factory=dict)
    debug_artifacts: dict[str, Any] = field(default_factory=dict, repr=False)

    def to_dict(self) -> dict[str, Any]:
        return {
            "stencil_value": self.stencil_value,
            "name": self.name,
            "node_id": self.node_id,
            "tier": self.tier.value,
            "status": self.status.value,
            "confidence": round(self.confidence, 4),
            "visible_pixels": self.visible_pixels,
            "cleaned_pixels": self.cleaned_pixels,
            "max_inscribed_radius_px": round(self.max_inscribed_radius_px, 2),
            "reason": self.reason,
            "bbox_xyxy": list(self.bbox_xyxy) if self.bbox_xyxy else None,
            "scores": {
                "dinov2": round(self.score_dinov2, 4) if self.score_dinov2 is not None else None,
                "sam2": round(self.score_sam2, 4) if self.score_sam2 is not None else None,
                "edge": round(self.score_edge, 4) if self.score_edge is not None else None,
            },
            "diagnostics": self.diagnostics,
        }


@dataclass
class InspectionReport:
    case_name: str
    real_image_name: str
    image_width: int
    image_height: int
    alignment_method: str
    alignment_score_before: float
    alignment_score_after: float
    alignment_shift_px: tuple[float, float]
    alignment_scale: float
    parts: list[PartInspectionResult]

    @property
    def counts(self) -> dict[str, int]:
        out = {s.value: 0 for s in PartStatus}
        for p in self.parts:
            out[p.status.value] += 1
        return out

    @property
    def overall_pass(self) -> bool:
        c = self.counts
        return c["ABSENT"] == 0 and c["UNCERTAIN"] == 0

    def to_dict(self) -> dict[str, Any]:
        c = self.counts
        return {
            "case_name": self.case_name,
            "real_image_name": self.real_image_name,
            "resolution": {"width": self.image_width, "height": self.image_height},
            "alignment": {
                "method": self.alignment_method,
                "score_before": round(self.alignment_score_before, 4),
                "score_after": round(self.alignment_score_after, 4),
                "shift_px": [round(self.alignment_shift_px[0], 2), round(self.alignment_shift_px[1], 2)],
                "scale": round(self.alignment_scale, 4),
            },
            "summary": {
                "overall_status": "PASS" if self.overall_pass else "FAIL",
                "total_parts": len(self.parts),
                "inspectable_parts": len(self.parts) - c["OCCLUDED_IN_VIEW"],
                **c,
            },
            "parts": [p.to_dict() for p in self.parts],
        }


def reclassify_report(
    report: InspectionReport,
    present_min: float,
    absent_max: float,
) -> InspectionReport:
    """Instant threshold re-evaluation for interactive UI sliders (no re-inference)."""
    updated: list[PartInspectionResult] = []
    for p in report.parts:
        if p.status == PartStatus.OCCLUDED_IN_VIEW:
            updated.append(p)
            continue
        if p.confidence >= present_min:
            new_status = PartStatus.PRESENT
        elif p.confidence <= absent_max:
            new_status = PartStatus.ABSENT
        else:
            new_status = PartStatus.UNCERTAIN

        updated.append(
            PartInspectionResult(
                stencil_value=p.stencil_value,
                name=p.name,
                node_id=p.node_id,
                tier=p.tier,
                status=new_status,
                confidence=p.confidence,
                visible_pixels=p.visible_pixels,
                cleaned_pixels=p.cleaned_pixels,
                max_inscribed_radius_px=p.max_inscribed_radius_px,
                reason=p.reason,
                bbox_xyxy=p.bbox_xyxy,
                crop_box_xyxy=p.crop_box_xyxy,
                score_dinov2=p.score_dinov2,
                score_sam2=p.score_sam2,
                score_edge=p.score_edge,
                diagnostics=p.diagnostics,
                debug_artifacts=p.debug_artifacts,
            )
        )
    return InspectionReport(
        case_name=report.case_name,
        real_image_name=report.real_image_name,
        image_width=report.image_width,
        image_height=report.image_height,
        alignment_method=report.alignment_method,
        alignment_score_before=report.alignment_score_before,
        alignment_score_after=report.alignment_score_after,
        alignment_shift_px=report.alignment_shift_px,
        alignment_scale=report.alignment_scale,
        parts=updated,
    )


def _extract_cleaned_part_mask(
    warped_mask: np.ndarray,
    part: PartSpec,
    crop_box: BoundingBox,
    config: dict[str, Any],
) -> tuple[np.ndarray, int, float]:
    x0, y0, x1, y1 = crop_box.as_xyxy()
    sub = (warped_mask[y0 : y1 + 1, x0 : x1 + 1] == part.stencil_value).astype(np.uint8)
    if not np.any(sub):
        return np.zeros_like(sub, dtype=np.uint8), 0, 0.0

    if part.primary_bbox is not None:
        pb = part.primary_bbox
        px0 = max(0, pb.x_min - x0)
        py0 = max(0, pb.y_min - y0)
        px1 = min(sub.shape[1] - 1, pb.x_max - x0)
        py1 = min(sub.shape[0] - 1, pb.y_max - y0)
        roi_gate = np.zeros_like(sub)
        roi_gate[py0 : py1 + 1, px0 : px1 + 1] = 1
        sub = sub * roi_gate

    schema_cfg = config.get("schema", {})
    min_comp_px = int(schema_cfg.get("min_component_pixels", 5))
    comp_ratio = float(schema_cfg.get("component_area_ratio", 0.05))

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(sub, connectivity=8)
    if num_labels <= 1:
        return np.zeros_like(sub, dtype=np.uint8), 0, 0.0

    comp_areas = stats[1:, cv2.CC_STAT_AREA]
    max_area = int(comp_areas.max())
    min_keep = max(min_comp_px, int(np.ceil(max_area * comp_ratio)))

    cleaned = np.zeros_like(sub, dtype=np.uint8)
    kept_any = False
    for idx in range(1, num_labels):
        if stats[idx, cv2.CC_STAT_AREA] >= min_keep:
            cleaned[labels == idx] = 255
            kept_any = True
    if not kept_any:
        largest = int(np.argmax(comp_areas)) + 1
        cleaned[labels == largest] = 255

    cleaned_px = int(np.count_nonzero(cleaned))
    dist = cv2.distanceTransform((cleaned > 0).astype(np.uint8), cv2.DIST_L2, 5)
    max_rad = float(dist.max()) if cleaned_px > 0 else 0.0
    return cleaned, cleaned_px, max_rad


def _build_local_ring_mask(part_mask: np.ndarray, config: dict[str, Any]) -> np.ndarray:
    ring_cfg = config.get("detector", {}).get("ring", {})
    min_w = int(ring_cfg.get("min_width_px", 8))
    max_w = int(ring_cfg.get("max_width_px", 48))
    frac = float(ring_cfg.get("bbox_fraction", 0.18))
    gap = int(ring_cfg.get("gap_px", 2))

    ys, xs = np.where(part_mask > 0)
    if ys.size == 0:
        return np.zeros_like(part_mask, dtype=np.uint8)

    diag = float(np.hypot(xs.max() - xs.min() + 1, ys.max() - ys.min() + 1))
    ring_w = int(np.clip(round(diag * frac), min_w, max_w))

    k_gap = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * gap + 1, 2 * gap + 1))
    k_outer = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * (gap + ring_w) + 1, 2 * (gap + ring_w) + 1))

    inner = cv2.dilate(part_mask, k_gap) if gap > 0 else part_mask
    outer = cv2.dilate(part_mask, k_outer)
    return cv2.subtract(outer, inner)


def _compute_crop_box_for_part(
    part: PartSpec,
    img_h: int,
    img_w: int,
    config: dict[str, Any],
) -> Optional[BoundingBox]:
    bbox = part.primary_bbox or part.raw_bbox
    if bbox is None or part.is_occluded:
        return None

    pad_cfg = config.get("schema", {}).get("adaptive_crop_padding", {})
    default_pads = {"MACRO": 1.35, "MEDIUM": 2.0, "SMALL": 2.8}
    pad_factor = float(pad_cfg.get(part.tier.value, default_pads.get(part.tier.value, 2.0)))
    min_crop = int(pad_cfg.get("min_crop_size_px", 96))

    cx, cy = bbox.center
    half_w = max(bbox.width * pad_factor / 2.0, min_crop / 2.0)
    half_h = max(bbox.height * pad_factor / 2.0, min_crop / 2.0)

    x_min = max(0, int(np.floor(cx - half_w)))
    y_min = max(0, int(np.floor(cy - half_h)))
    x_max = min(img_w - 1, int(np.ceil(cx + half_w)))
    y_max = min(img_h - 1, int(np.ceil(cy + half_h)))
    return BoundingBox(x_min=x_min, y_min=y_min, x_max=x_max, y_max=y_max)


class MultiSignalInspector:
    """Orchestrates DINOv2 + SAM 2.1 + Directional Edge inspection across all CAD parts."""

    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config
        self.dinov2 = DINOv2Signal(config)
        self.sam2 = SAM2Signal(config)
        self.edge = EdgeSignal(config)

    def inspect(
        self,
        case: InspectionCase,
        real_bgr: np.ndarray,
        alignment: AlignmentResult,
        real_image_name: str,
        keep_debug_artifacts: bool = False,
    ) -> InspectionReport:
        det_cfg = self.config.get("detector", {})
        occ_cfg = det_cfg.get("occlusion_guard", {})
        min_insp_px = int(occ_cfg.get("min_inspectable_pixels", 90))
        min_rad_px = float(occ_cfg.get("min_inscribed_radius_px", 2.5))

        weights_cfg = det_cfg.get("weights", {})
        thresh_cfg = det_cfg.get("thresholds", {})
        present_min = float(thresh_cfg.get("present_min", 0.56))
        absent_max = float(thresh_cfg.get("absent_max", 0.42))

        img_h, img_w = real_bgr.shape[:2]
        warped_parts = recompute_parts_for_mask(case.parts, alignment.warped_mask, self.config)
        macro_ids = [p.stencil_value for p in warped_parts if p.tier == PartTier.MACRO]

        results: list[PartInspectionResult] = []
        for part in warped_parts:
            if part.is_occluded or part.visible_pixels == 0:
                results.append(
                    PartInspectionResult(
                        stencil_value=part.stencil_value,
                        name=part.name,
                        node_id=part.node_id,
                        tier=PartTier.OCCLUDED,
                        status=PartStatus.OCCLUDED_IN_VIEW,
                        confidence=1.0,
                        visible_pixels=part.visible_pixels,
                        cleaned_pixels=0,
                        max_inscribed_radius_px=0.0,
                        reason="zero_pixels_in_cad_view",
                        bbox_xyxy=None,
                        crop_box_xyxy=None,
                    )
                )
                continue

            crop_box = _compute_crop_box_for_part(part, img_h, img_w, self.config)
            if crop_box is None:
                continue

            part_mask, cleaned_px, max_rad = _extract_cleaned_part_mask(
                alignment.warped_mask, part, crop_box, self.config
            )

            if cleaned_px < min_insp_px or max_rad < min_rad_px:
                results.append(
                    PartInspectionResult(
                        stencil_value=part.stencil_value,
                        name=part.name,
                        node_id=part.node_id,
                        tier=part.tier,
                        status=PartStatus.OCCLUDED_IN_VIEW,
                        confidence=1.0,
                        visible_pixels=part.visible_pixels,
                        cleaned_pixels=cleaned_px,
                        max_inscribed_radius_px=max_rad,
                        reason=f"grazing_sliver_occluded(px={cleaned_px},r={max_rad:.1f}px)",
                        bbox_xyxy=part.primary_bbox.as_xyxy() if part.primary_bbox else None,
                        crop_box_xyxy=crop_box.as_xyxy(),
                    )
                )
                continue

            x0, y0, x1, y1 = crop_box.as_xyxy()
            cad_crop = alignment.warped_fg_bgr[y0 : y1 + 1, x0 : x1 + 1]
            real_crop = real_bgr[y0 : y1 + 1, x0 : x1 + 1]
            sub_stencil = alignment.warped_mask[y0 : y1 + 1, x0 : x1 + 1]

            assembly_mask = (sub_stencil > 0).astype(np.uint8) * 255
            other_nonmacro_mask: Optional[np.ndarray] = None
            if part.tier != PartTier.MACRO:
                other_bool = (sub_stencil > 0) & (sub_stencil != part.stencil_value)
                if macro_ids:
                    other_bool &= ~np.isin(sub_stencil, macro_ids)
                other_nonmacro_mask = other_bool.astype(np.uint8) * 255

            ring_mask = _build_local_ring_mask(part_mask, self.config)

            d_out: DINOv2SignalOutput = self.dinov2.compute(
                cad_crop, real_crop, part_mask, ring_mask, assembly_mask=assembly_mask
            )
            s_out: SAM2SignalOutput = self.sam2.compute(real_crop, part_mask, ring_mask)
            e_out: EdgeSignalOutput = self.edge.compute(
                cad_crop, real_crop, part_mask, ring_mask, other_nonmacro_mask=other_nonmacro_mask
            )

            # Deep-core empty-void gate: if CAD has rich central 3D geometry (e.g. hex bore)
            # but Real's deep core is featureless AND DINOv2 disagrees, dampen SAM 2 hole-spoofing.
            sam_score_eff = s_out.score
            sam_void_dampened = False
            if e_out.has_rich_interior and e_out.internal_agreement < 0.45 and d_out.score < 0.50:
                damp = float(np.clip(e_out.internal_agreement / 0.50, 0.12, 1.0))
                sam_score_eff = s_out.score * damp
                sam_void_dampened = True

            tier_w = weights_cfg.get(part.tier.value, {"dinov2": 0.35, "sam2": 0.35, "edge": 0.30})
            w_d = float(tier_w.get("dinov2", 0.35))
            w_s = float(tier_w.get("sam2", 0.35))
            w_e = float(tier_w.get("edge", 0.30))
            w_sum = max(w_d + w_s + w_e, 1e-6)

            fused = (w_d * d_out.score + w_s * sam_score_eff + w_e * e_out.score) / w_sum

            if fused >= present_min:
                status = PartStatus.PRESENT
            elif fused <= absent_max:
                status = PartStatus.ABSENT
            else:
                status = PartStatus.UNCERTAIN

            debug_art = {}
            if keep_debug_artifacts:
                debug_art = {
                    "cad_crop": cad_crop,
                    "real_crop": real_crop,
                    "part_mask": part_mask,
                    "ring_mask": ring_mask,
                    "sam_mask": s_out.pred_mask,
                    "sam_pos_pts": s_out.pos_points,
                    "sam_neg_pts": s_out.neg_points,
                    "edge_vis": e_out.edge_vis_bgr,
                }

            results.append(
                PartInspectionResult(
                    stencil_value=part.stencil_value,
                    name=part.name,
                    node_id=part.node_id,
                    tier=part.tier,
                    status=status,
                    confidence=float(fused),
                    visible_pixels=part.visible_pixels,
                    cleaned_pixels=cleaned_px,
                    max_inscribed_radius_px=max_rad,
                    reason="multi_signal_ensemble",
                    bbox_xyxy=part.primary_bbox.as_xyxy() if part.primary_bbox else None,
                    crop_box_xyxy=crop_box.as_xyxy(),
                    score_dinov2=d_out.score,
                    score_sam2=sam_score_eff,
                    score_edge=e_out.score,
                    diagnostics={
                        "dinov2_sim_fg": round(d_out.sim_fg, 4),
                        "dinov2_ring_spoof": round(d_out.sim_ring_spoof, 4),
                        "dinov2_margin": round(d_out.margin, 4),
                        "dinov2_contrast_ratio": round(d_out.self_contrast_ratio, 4),
                        "sam2_raw_score": round(s_out.score, 4),
                        "sam2_iou": round(s_out.iou, 4),
                        "sam2_bf1": round(s_out.boundary_f1, 4),
                        "sam2_void_dampened": sam_void_dampened,
                        "sam2_backend": s_out.backend_used,
                        "edge_dir_agree": round(e_out.directional_agreement, 4),
                        "edge_border_agree": round(e_out.border_agreement, 4),
                        "edge_internal_agree": round(e_out.internal_agreement, 4),
                        "edge_deep_core_px": e_out.deep_core_edge_px,
                        "edge_unshared_ratio": round(e_out.unshared_border_ratio, 3),
                        "edge_grad_ratio": round(e_out.grad_energy_ratio, 4),
                    },
                    debug_artifacts=debug_art,
                )
            )

        return InspectionReport(
            case_name=case.case_dir.name,
            real_image_name=real_image_name,
            image_width=img_w,
            image_height=img_h,
            alignment_method=alignment.method,
            alignment_score_before=alignment.score_before,
            alignment_score_after=alignment.score_after,
            alignment_shift_px=alignment.estimated_shift_px,
            alignment_scale=alignment.estimated_scale,
            parts=results,
        )