"""
Unit & Contract Regression Tests for CAD-to-Real Inspection Pipeline.

Run:
    pytest -v tests/test_pipeline.py
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from src.alignment import warp_cad_and_mask
from src.inspector import (
    InspectionReport,
    PartInspectionResult,
    PartStatus,
    reclassify_report,
)
from src.schema import (
    PartTier,
    extract_stencil_channel,
    load_case,
    load_config,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = REPO_ROOT / "configs" / "default.yaml"


def test_dynamic_json_key_normalization(tmp_path: Path) -> None:
    """load_case must work regardless of top-level JSON key ('Mask_00_00.bmp' vs '0000_00.bmp')."""
    sample_payload = {
        "arbitrary_custom_mask_key_99.bmp": [
            {"StencilValue": 1, "Name": "housing_box", "NodeId": 10},
            {"StencilValue": 2, "Name": "M8_bolt_1", "NodeId": 20},
        ]
    }
    (tmp_path / "0000.json").write_text(json.dumps(sample_payload), encoding="utf-8")

    fg = np.full((64, 64, 3), 100, dtype=np.uint8)
    bg = np.full((64, 64, 3), 110, dtype=np.uint8)
    bmp = np.zeros((64, 64, 3), dtype=np.uint8)
    bmp[5:55, 5:55, 2] = 1
    bmp[20:35, 20:35, 2] = 2

    cv2.imwrite(str(tmp_path / "FG_00.png"), fg)
    cv2.imwrite(str(tmp_path / "BG_00.png"), bg)
    cv2.imwrite(str(tmp_path / "Mask_00_00.bmp"), bmp)

    case = load_case(tmp_path)
    assert case.json_top_key == "arbitrary_custom_mask_key_99.bmp"
    assert len(case.parts) == 2
    assert case.parts_by_id[1].name == "housing_box"
    assert case.parts_by_id[2].name == "M8_bolt_1"


def test_stencil_channel_extraction_prefers_red_channel() -> None:
    """3-channel BMP with IDs stored solely in BGR channel 2 (Red) must decode losslessly."""
    bmp = np.zeros((64, 64, 3), dtype=np.uint8)
    bmp[10:30, 10:30, 2] = 7
    bmp[35:55, 35:55, 2] = 24

    mask, ch_idx, ch_name = extract_stencil_channel(
        bmp,
        expected_ids={7, 24},
        preferred_channel="R",
        auto_fallback=True,
    )
    assert mask.shape == (64, 64)
    assert mask.dtype == np.uint8
    assert set(np.unique(mask).tolist()) == {0, 7, 24}
    assert ch_idx == 2
    assert ch_name == "R"


def test_lossless_nearest_neighbor_mask_warping() -> None:
    """Warping a stencil mask must NEVER invent interpolated/blended stencil IDs."""
    h, w = 200, 240
    fg = np.full((h, w, 3), 120, dtype=np.uint8)
    mask = np.zeros((h, w), dtype=np.uint8)
    mask[20:100, 30:110] = 2
    mask[40:80, 50:90] = 25
    mask[120:170, 140:200] = 10

    angle = np.deg2rad(3.5)
    scale = 1.03
    H = np.array(
        [
            [scale * np.cos(angle), -scale * np.sin(angle), 7.4],
            [scale * np.sin(angle), scale * np.cos(angle), -5.2],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )

    _, warped_mask = warp_cad_and_mask(fg, mask, H, (w, h))
    orig_ids = set(np.unique(mask).tolist())
    warped_ids = set(np.unique(warped_mask).tolist())

    assert warped_mask.dtype == np.uint8
    assert warped_ids.issubset(orig_ids), f"Interpolated phantom IDs created: {warped_ids - orig_ids}"
    assert {2, 10, 25}.issubset(warped_ids)


def test_reclassify_report_preserves_occluded_parts() -> None:
    """Interactive threshold changes must reclassify inspectable parts while leaving OCCLUDED_IN_VIEW untouched."""
    parts = [
        PartInspectionResult(
            stencil_value=1,
            name="box",
            node_id=1,
            tier=PartTier.MACRO,
            status=PartStatus.PRESENT,
            confidence=0.75,
            visible_pixels=50000,
            cleaned_pixels=50000,
            max_inscribed_radius_px=80.0,
            reason="multi_signal_ensemble",
            bbox_xyxy=(0, 0, 100, 100),
            crop_box_xyxy=(0, 0, 100, 100),
            score_dinov2=0.8,
            score_sam2=0.7,
            score_edge=0.75,
        ),
        PartInspectionResult(
            stencil_value=2,
            name="washer_borderline",
            node_id=2,
            tier=PartTier.MEDIUM,
            status=PartStatus.UNCERTAIN,
            confidence=0.50,
            visible_pixels=5000,
            cleaned_pixels=5000,
            max_inscribed_radius_px=20.0,
            reason="multi_signal_ensemble",
            bbox_xyxy=(10, 10, 50, 50),
            crop_box_xyxy=(0, 0, 80, 80),
            score_dinov2=0.5,
            score_sam2=0.5,
            score_edge=0.5,
        ),
        PartInspectionResult(
            stencil_value=3,
            name="hidden_back_nut",
            node_id=3,
            tier=PartTier.OCCLUDED,
            status=PartStatus.OCCLUDED_IN_VIEW,
            confidence=1.0,
            visible_pixels=0,
            cleaned_pixels=0,
            max_inscribed_radius_px=0.0,
            reason="zero_pixels_in_cad_view",
            bbox_xyxy=None,
            crop_box_xyxy=None,
        ),
    ]
    report = InspectionReport(
        case_name="synthetic",
        real_image_name="test.png",
        image_width=100,
        image_height=100,
        alignment_method="identity",
        alignment_score_before=0.9,
        alignment_score_after=0.9,
        alignment_shift_px=(0.0, 0.0),
        alignment_scale=1.0,
        parts=parts,
    )

    strict = reclassify_report(report, present_min=0.60, absent_max=0.52)
    assert strict.parts[0].status == PartStatus.PRESENT
    assert strict.parts[1].status == PartStatus.ABSENT
    assert strict.parts[2].status == PartStatus.OCCLUDED_IN_VIEW
    assert strict.overall_pass is False

    lenient = reclassify_report(report, present_min=0.45, absent_max=0.30)
    assert lenient.parts[1].status == PartStatus.PRESENT
    assert lenient.parts[2].status == PartStatus.OCCLUDED_IN_VIEW
    assert lenient.overall_pass is True


@pytest.mark.skipif(not (REPO_ROOT / "Mask_00_00.bmp").exists(), reason="Sample dataset not in repo root")
def test_case1_schema_zero_orphaned_ids() -> None:
    """Verify Case 1 loads cleanly with zero orphaned stencil IDs and valid occluded tagging."""
    cfg = load_config(CONFIG_PATH)
    case = load_case(REPO_ROOT, cfg)
    assert len(case.parts) == 32
    assert len(case.orphaned_mask_ids) == 0
    occluded = [p for p in case.parts if p.is_occluded]
    assert len(occluded) == 3