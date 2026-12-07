"""
Dynamic dataset contract loader, lossless stencil-channel decoder,
connected-component bleed cleaner, and scale-tier classifier.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np
import yaml

logger = logging.getLogger(__name__)

CHANNEL_NAME_TO_BGR_IDX = {"B": 0, "G": 1, "R": 2, "A": 3}
BGR_IDX_TO_CHANNEL_NAME = {0: "B", 1: "G", 2: "R", 3: "A"}


class PartTier(str, Enum):
    MACRO = "MACRO"
    MEDIUM = "MEDIUM"
    SMALL = "SMALL"
    OCCLUDED = "OCCLUDED_IN_VIEW"


@dataclass(frozen=True)
class BoundingBox:
    """Inclusive pixel bounding box (x_min, y_min, x_max, y_max)."""

    x_min: int
    y_min: int
    x_max: int
    y_max: int

    @property
    def width(self) -> int:
        return self.x_max - self.x_min + 1

    @property
    def height(self) -> int:
        return self.y_max - self.y_min + 1

    @property
    def area(self) -> int:
        return self.width * self.height

    @property
    def center(self) -> tuple[float, float]:
        return ((self.x_min + self.x_max) / 2.0, (self.y_min + self.y_max) / 2.0)

    def as_xyxy(self) -> tuple[int, int, int, int]:
        return (self.x_min, self.y_min, self.x_max, self.y_max)

    def as_xywh(self) -> tuple[int, int, int, int]:
        return (self.x_min, self.y_min, self.width, self.height)


@dataclass
class PartSpec:
    """Metadata and spatial footprint for a single cataloged CAD part."""

    stencil_value: int
    name: str
    node_id: int
    visible_pixels: int
    area_pct: float
    tier: PartTier
    is_occluded: bool
    raw_bbox: Optional[BoundingBox]
    primary_bbox: Optional[BoundingBox]
    num_components: int = 0
    has_stray_bleed: bool = False


@dataclass
class InspectionCase:
    """Validated bundle of CAD render, lossless stencil mask, JSON BOM, and Real images."""

    case_dir: Path
    json_path: Path
    mask_path: Path
    fg_path: Path
    real_paths: list[Path]
    json_top_key: str
    stencil_channel_idx: int
    stencil_channel_name: str
    image_height: int
    image_width: int
    fg_bgr: np.ndarray
    fg_alpha: Optional[np.ndarray]
    mask: np.ndarray
    parts: list[PartSpec]
    orphaned_mask_ids: set[int] = field(default_factory=set)

    @property
    def parts_by_id(self) -> dict[int, PartSpec]:
        return {p.stencil_value: p for p in self.parts}

    @property
    def visible_parts(self) -> list[PartSpec]:
        return [p for p in self.parts if not p.is_occluded]

    @property
    def occluded_parts(self) -> list[PartSpec]:
        return [p for p in self.parts if p.is_occluded]

    def get_part_mask(self, stencil_value: int) -> np.ndarray:
        """Return uint8 binary mask (0 or 255) for a single part ID."""
        return ((self.mask == stencil_value).astype(np.uint8)) * 255

    def get_foreground_mask(self) -> np.ndarray:
        """Return uint8 binary mask (0 or 255) covering all CAD stencil parts."""
        return ((self.mask > 0).astype(np.uint8)) * 255

    def get_padded_crop_box(
        self,
        part: PartSpec,
        config: Optional[dict[str, Any]] = None,
        use_primary_bbox: bool = True,
    ) -> Optional[BoundingBox]:
        """Compute adaptive native-resolution crop box around a visible part."""
        bbox = part.primary_bbox if (use_primary_bbox and part.primary_bbox is not None) else part.raw_bbox
        if bbox is None or part.is_occluded:
            return None

        pad_cfg = (config or {}).get("schema", {}).get("adaptive_crop_padding", {})
        default_pads = {"MACRO": 1.35, "MEDIUM": 2.0, "SMALL": 2.8}
        pad_factor = float(pad_cfg.get(part.tier.value, default_pads.get(part.tier.value, 2.0)))
        min_crop = int(pad_cfg.get("min_crop_size_px", 96))

        cx, cy = bbox.center
        half_w = max(bbox.width * pad_factor / 2.0, min_crop / 2.0)
        half_h = max(bbox.height * pad_factor / 2.0, min_crop / 2.0)

        x_min = max(0, int(np.floor(cx - half_w)))
        y_min = max(0, int(np.floor(cy - half_h)))
        x_max = min(self.image_width - 1, int(np.ceil(cx + half_w)))
        y_max = min(self.image_height - 1, int(np.ceil(cy + half_h)))
        return BoundingBox(x_min=x_min, y_min=y_min, x_max=x_max, y_max=y_max)


def load_config(config_path: str | Path = "configs/default.yaml") -> dict[str, Any]:
    """Load YAML configuration safely."""
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path.resolve()}")
    with path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    return cfg


def load_image_bgr_and_alpha(image_path: Path) -> tuple[np.ndarray, Optional[np.ndarray]]:
    """
    Load an image via cv2.IMREAD_UNCHANGED and normalize into:
      - bgr: (H, W, 3) uint8
      - alpha: (H, W) uint8 or None
    """
    raw = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
    if raw is None:
        raise FileNotFoundError(f"Failed to read image: {image_path}")
    if raw.dtype != np.uint8:
        raise ValueError(f"Expected uint8 image at {image_path}, got {raw.dtype}")

    if raw.ndim == 2:
        bgr = cv2.cvtColor(raw, cv2.COLOR_GRAY2BGR)
        return bgr, None
    if raw.shape[2] == 3:
        return raw, None
    if raw.shape[2] == 4:
        return raw[:, :, :3].copy(), raw[:, :, 3].copy()
    raise ValueError(f"Unsupported channel count {raw.shape[2]} in {image_path}")


def extract_stencil_channel(
    mask_raw: np.ndarray,
    expected_ids: set[int],
    preferred_channel: str = "R",
    auto_fallback: bool = True,
) -> tuple[np.ndarray, int, str]:
    """
    Extract the single-channel uint8 stencil ID map from Mask_00_00.bmp.

    EDA verified that both Case 1 and Case 2 store StencilValues exclusively in
    the Red channel (OpenCV BGR index 2), while B and G are identically 0.
    """
    if mask_raw.dtype != np.uint8:
        raise ValueError(f"Stencil mask must be uint8, got {mask_raw.dtype}")

    if mask_raw.ndim == 2:
        return mask_raw.copy(), 0, "GRAY"

    num_channels = mask_raw.shape[2]
    pref_key = preferred_channel.upper()
    if pref_key not in CHANNEL_NAME_TO_BGR_IDX:
        raise ValueError(f"Invalid preferred_channel '{preferred_channel}'. Use B, G, R, or A.")
    pref_idx = CHANNEL_NAME_TO_BGR_IDX[pref_key]

    def _score_channel(ch_idx: int) -> tuple[int, int]:
        uniq = set(int(v) for v in np.unique(mask_raw[:, :, ch_idx])) - {0}
        overlap = len(uniq & expected_ids)
        orphans = len(uniq - expected_ids)
        return overlap, orphans

    if pref_idx < num_channels:
        overlap, orphans = _score_channel(pref_idx)
        if overlap > 0 and orphans == 0:
            return mask_raw[:, :, pref_idx].copy(), pref_idx, pref_key
        if not auto_fallback:
            raise ValueError(
                f"Preferred stencil channel '{pref_key}' (idx={pref_idx}) had "
                f"overlap={overlap}, orphans={orphans} against JSON IDs."
            )
        logger.warning(
            "Preferred channel '%s' had overlap=%d, orphans=%d; scanning all channels.",
            pref_key,
            overlap,
            orphans,
        )

    best_idx = -1
    best_key = (-1, -10**9)  # maximize overlap, minimize orphans
    for ch_idx in range(min(num_channels, 4)):
        overlap, orphans = _score_channel(ch_idx)
        key = (overlap, -orphans)
        if key > best_key:
            best_key = key
            best_idx = ch_idx

    if best_idx < 0 or best_key[0] <= 0:
        raise ValueError("No mask channel contains any valid StencilValue IDs from 0000.json.")

    ch_name = BGR_IDX_TO_CHANNEL_NAME.get(best_idx, str(best_idx))
    return mask_raw[:, :, best_idx].copy(), best_idx, ch_name


def _analyze_part_footprint(
    binary_mask: np.ndarray,
    total_pixels: int,
    min_visible_pixels: int,
    min_component_pixels: int,
    component_area_ratio: float,
    macro_min_pct: float,
    medium_min_pct: float,
) -> tuple[int, float, PartTier, bool, Optional[BoundingBox], Optional[BoundingBox], int, bool]:
    """Compute pixel area, tier, raw bbox, and connected-component cleaned primary bbox."""
    ys, xs = np.where(binary_mask > 0)
    area = int(ys.size)
    if area < min_visible_pixels:
        return 0, 0.0, PartTier.OCCLUDED, True, None, None, 0, False

    area_pct = (area / float(total_pixels)) * 100.0
    if area_pct >= macro_min_pct:
        tier = PartTier.MACRO
    elif area_pct >= medium_min_pct:
        tier = PartTier.MEDIUM
    else:
        tier = PartTier.SMALL

    raw_bbox = BoundingBox(
        x_min=int(xs.min()),
        y_min=int(ys.min()),
        x_max=int(xs.max()),
        y_max=int(ys.max()),
    )

    # Connected-component analysis to prevent stray 1-4px CAD aliasing bleed
    # from blowing up a fastener's ROI crop across the entire assembly box.
    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(binary_mask, connectivity=8)
    num_components = max(0, num_labels - 1)
    if num_components <= 1:
        return area, area_pct, tier, False, raw_bbox, raw_bbox, num_components, False

    comp_areas = stats[1:, cv2.CC_STAT_AREA]
    max_comp_area = int(comp_areas.max())
    min_keep = max(min_component_pixels, int(np.ceil(max_comp_area * component_area_ratio)))

    kept_indices = [idx for idx in range(1, num_labels) if stats[idx, cv2.CC_STAT_AREA] >= min_keep]
    if not kept_indices:
        # Always keep at least the single largest component
        kept_indices = [int(np.argmax(comp_areas)) + 1]

    x_mins = [int(stats[i, cv2.CC_STAT_LEFT]) for i in kept_indices]
    y_mins = [int(stats[i, cv2.CC_STAT_TOP]) for i in kept_indices]
    x_maxs = [int(stats[i, cv2.CC_STAT_LEFT] + stats[i, cv2.CC_STAT_WIDTH] - 1) for i in kept_indices]
    y_maxs = [int(stats[i, cv2.CC_STAT_TOP] + stats[i, cv2.CC_STAT_HEIGHT] - 1) for i in kept_indices]

    primary_bbox = BoundingBox(
        x_min=min(x_mins),
        y_min=min(y_mins),
        x_max=max(x_maxs),
        y_max=max(y_maxs),
    )

    # Flag bleed when raw bbox area is significantly larger (>1.5x) than cleaned primary bbox
    has_stray_bleed = raw_bbox.area > int(primary_bbox.area * 1.5)
    return area, area_pct, tier, False, raw_bbox, primary_bbox, num_components, has_stray_bleed


def recompute_parts_for_mask(
    parts: list[PartSpec],
    stencil_mask: np.ndarray,
    config: Optional[dict[str, Any]] = None,
) -> list[PartSpec]:
    """
    Recompute per-part footprints and bounding boxes after warping a stencil mask
    into the target Real image coordinate frame.
    """
    schema_cfg = (config or {}).get("schema", {})
    tier_cfg = schema_cfg.get("tier_thresholds_pct", {})
    min_visible_px = int(schema_cfg.get("min_visible_pixels", 1))
    min_comp_px = int(schema_cfg.get("min_component_pixels", 5))
    comp_ratio = float(schema_cfg.get("component_area_ratio", 0.05))
    macro_min = float(tier_cfg.get("macro_min_pct", 1.0))
    medium_min = float(tier_cfg.get("medium_min_pct", 0.05))

    total_pixels = int(stencil_mask.shape[0] * stencil_mask.shape[1])
    updated: list[PartSpec] = []

    for part in parts:
        binary = (stencil_mask == part.stencil_value).astype(np.uint8)
        (
            area,
            area_pct,
            tier,
            is_occluded,
            raw_bbox,
            primary_bbox,
            num_comps,
            has_bleed,
        ) = _analyze_part_footprint(
            binary_mask=binary,
            total_pixels=total_pixels,
            min_visible_pixels=min_visible_px,
            min_component_pixels=min_comp_px,
            component_area_ratio=comp_ratio,
            macro_min_pct=macro_min,
            medium_min_pct=medium_min,
        )
        updated.append(
            PartSpec(
                stencil_value=part.stencil_value,
                name=part.name,
                node_id=part.node_id,
                visible_pixels=area,
                area_pct=area_pct,
                tier=tier,
                is_occluded=is_occluded,
                raw_bbox=raw_bbox,
                primary_bbox=primary_bbox,
                num_components=num_comps,
                has_stray_bleed=has_bleed,
            )
        )
    return updated


def load_case(
    case_dir: str | Path,
    config: Optional[dict[str, Any]] = None,
) -> InspectionCase:
    """
    Load and validate a complete inspection case directory (Case 1 or Case 2).

    Enforces:
      1. Dynamic JSON top-level key resolution (handles 'Mask_00_00.bmp' vs '0000_00.bmp').
      2. Lossless cv2.IMREAD_UNCHANGED mask loading on the uncompressed .bmp.
      3. Strict channel extraction and JSON StencilValue verification.
      4. Zero-pixel occlusion labeling and bleed-cleaned primary bounding boxes.
    """
    cfg = config if config is not None else {}
    ds_cfg = cfg.get("dataset", {})
    schema_cfg = cfg.get("schema", {})
    tier_cfg = schema_cfg.get("tier_thresholds_pct", {})

    root = Path(case_dir)
    if not root.exists():
        raise FileNotFoundError(f"Case directory does not exist: {root.resolve()}")

    json_path = root / ds_cfg.get("json_filename", "0000.json")
    mask_path = root / ds_cfg.get("mask_filename", "Mask_00_00.bmp")
    fg_path = root / ds_cfg.get("fg_filename", "FG_00.png")
    real_glob = ds_cfg.get("real_glob", "BG_00*.png")
    real_paths = sorted(root.glob(real_glob))

    for req_path in (json_path, mask_path, fg_path):
        if not req_path.exists():
            raise FileNotFoundError(f"Required dataset file missing: {req_path}")
    if not real_paths:
        raise FileNotFoundError(f"No real images matching '{real_glob}' found in {root}")
    if mask_path.suffix.lower() in {".jpg", ".jpeg", ".webp"}:
        raise ValueError(f"Lossy mask format forbidden: {mask_path.name}")

    # 1. Dynamic JSON load (never hardcode top-level key)
    with json_path.open("r", encoding="utf-8") as f:
        raw_json = json.load(f)
    if not isinstance(raw_json, dict) or not raw_json:
        raise ValueError(f"Invalid JSON schema in {json_path}")
    top_key = next(iter(raw_json.keys()))
    raw_parts = raw_json[top_key]
    if not isinstance(raw_parts, list):
        raise ValueError(f"Expected list under JSON key '{top_key}' in {json_path}")

    expected_ids = {int(p["StencilValue"]) for p in raw_parts}

    # 2. Load FG render and lossless BMP stencil mask
    fg_bgr, fg_alpha = load_image_bgr_and_alpha(fg_path)
    mask_raw = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)
    if mask_raw is None:
        raise FileNotFoundError(f"Failed to read stencil mask: {mask_path}")

    stencil_mask, ch_idx, ch_name = extract_stencil_channel(
        mask_raw=mask_raw,
        expected_ids=expected_ids,
        preferred_channel=str(ds_cfg.get("stencil_channel", "R")),
        auto_fallback=bool(ds_cfg.get("auto_channel_fallback", True)),
    )

    if stencil_mask.shape[:2] != fg_bgr.shape[:2]:
        raise ValueError(
            f"Resolution mismatch between FG {fg_bgr.shape[:2]} and Mask {stencil_mask.shape[:2]}"
        )

    # 3. Cross-check mask IDs vs JSON IDs
    unique_mask_ids = set(int(v) for v in np.unique(stencil_mask)) - {0}
    orphaned_ids = unique_mask_ids - expected_ids
    if orphaned_ids:
        logger.warning("Found orphaned mask IDs not present in JSON: %s", sorted(orphaned_ids))

    # 4. Build per-part specs
    h, w = stencil_mask.shape[:2]
    total_pixels = h * w
    min_visible_px = int(schema_cfg.get("min_visible_pixels", 1))
    min_comp_px = int(schema_cfg.get("min_component_pixels", 5))
    comp_ratio = float(schema_cfg.get("component_area_ratio", 0.05))
    macro_min = float(tier_cfg.get("macro_min_pct", 1.0))
    medium_min = float(tier_cfg.get("medium_min_pct", 0.05))

    parts: list[PartSpec] = []
    for entry in raw_parts:
        sv = int(entry["StencilValue"])
        name = str(entry["Name"])
        node_id = int(entry.get("NodeId", 0))
        binary = (stencil_mask == sv).astype(np.uint8)
        (
            area,
            area_pct,
            tier,
            is_occluded,
            raw_bbox,
            primary_bbox,
            num_comps,
            has_bleed,
        ) = _analyze_part_footprint(
            binary_mask=binary,
            total_pixels=total_pixels,
            min_visible_pixels=min_visible_px,
            min_component_pixels=min_comp_px,
            component_area_ratio=comp_ratio,
            macro_min_pct=macro_min,
            medium_min_pct=medium_min,
        )
        parts.append(
            PartSpec(
                stencil_value=sv,
                name=name,
                node_id=node_id,
                visible_pixels=area,
                area_pct=area_pct,
                tier=tier,
                is_occluded=is_occluded,
                raw_bbox=raw_bbox,
                primary_bbox=primary_bbox,
                num_components=num_comps,
                has_stray_bleed=has_bleed,
            )
        )

    return InspectionCase(
        case_dir=root,
        json_path=json_path,
        mask_path=mask_path,
        fg_path=fg_path,
        real_paths=real_paths,
        json_top_key=top_key,
        stencil_channel_idx=ch_idx,
        stencil_channel_name=ch_name,
        image_height=h,
        image_width=w,
        fg_bgr=fg_bgr,
        fg_alpha=fg_alpha,
        mask=stencil_mask,
        parts=parts,
        orphaned_mask_ids=orphaned_ids,
    )