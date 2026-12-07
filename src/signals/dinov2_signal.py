"""
Signal 1: DINOv2 Dense Patch Similarity + Foreground-vs-Ring Contrast Margin.

Key engineering features:
  - Loads official Meta DINOv2 via `timm` (Hugging Face Hub) with `torch.hub` fallback.
  - Neutralizes outside-assembly background pixels (`assembly_mask == 0`) to identical
    mid-gray (128, 128, 128) in both CAD and Real crops.
  - Evaluates pure RGB dense patch cosine similarity in bounded feature space (112x112).
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Any, Optional

import cv2
import numpy as np
import torch
import torch.nn.functional as F

logger = logging.getLogger(__name__)

_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
_MODEL_CACHE: dict[tuple[str, str, int], torch.nn.Module] = {}

_TIMM_MODEL_MAP = {
    "dinov2_vits14": "vit_small_patch14_dinov2.lvd142m",
    "dinov2_vitb14": "vit_base_patch14_dinov2.lvd142m",
    "dinov2_vitl14": "vit_large_patch14_dinov2.lvd142m",
    "dinov2_vits14_reg": "vit_small_patch14_reg4_dinov2.lvd142m",
    "dinov2_vitb14_reg": "vit_base_patch14_reg4_dinov2.lvd142m",
}


@dataclass
class DINOv2SignalOutput:
    score: float
    sim_fg: float
    sim_ring_spoof: float
    margin: float
    self_contrast_ratio: float
    sim_map: np.ndarray


class DINOv2Signal:
    """Mask-isolated DINOv2 dense feature comparator."""

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        cfg = (config or {}).get("detector", {}).get("dinov2", {})
        self.model_name = str(cfg.get("model_name", "dinov2_vits14"))
        self.input_size = int(cfg.get("input_size", 224))
        if self.input_size % 14 != 0:
            self.input_size = max(14, (self.input_size // 14) * 14)

        self.eval_size = int(cfg.get("eval_size", 112))

        dev_cfg = str(cfg.get("device", "auto"))
        if dev_cfg == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(dev_cfg)

        self.sim_weight = float(cfg.get("sim_weight", 0.65))
        self.margin_weight = float(cfg.get("margin_weight", 0.35))
        self.model = self._load_model()

    def _load_model(self) -> torch.nn.Module:
        cache_key = (self.model_name, str(self.device), self.input_size)
        if cache_key in _MODEL_CACHE:
            return _MODEL_CACHE[cache_key]

        try:
            import timm

            timm_name = _TIMM_MODEL_MAP.get(self.model_name, self.model_name)
            logger.info("Loading DINOv2 via timm ('%s') on %s...", timm_name, self.device)
            model = timm.create_model(
                timm_name,
                pretrained=True,
                num_classes=0,
                img_size=self.input_size,
            )
            model = model.to(self.device).eval()
            _MODEL_CACHE[cache_key] = model
            return model
        except ImportError:
            logger.info("timm not installed; using torch.hub with skip_validation=True.")
        except Exception as exc:
            logger.warning("timm load failed (%s); falling back to torch.hub.", exc)

        logger.info("Loading DINOv2 via torch.hub ('%s') on %s...", self.model_name, self.device)
        model = torch.hub.load(
            "facebookresearch/dinov2",
            self.model_name,
            skip_validation=True,
            trust_repo=True,
        )
        model = model.to(self.device).eval()
        _MODEL_CACHE[cache_key] = model
        return model

    @staticmethod
    def _neutralize_outside_assembly(
        cad_bgr: np.ndarray,
        real_bgr: np.ndarray,
        assembly_mask: Optional[np.ndarray],
    ) -> tuple[np.ndarray, np.ndarray]:
        if assembly_mask is None or np.all(assembly_mask > 0):
            return cad_bgr, real_bgr

        k11 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
        keep = cv2.dilate((assembly_mask > 0).astype(np.uint8) * 255, k11) > 0
        cad_out = cad_bgr.copy()
        real_out = real_bgr.copy()
        cad_out[~keep] = (128, 128, 128)
        real_out[~keep] = (128, 128, 128)
        return cad_out, real_out

    def _preprocess_pair(self, cad_bgr: np.ndarray, real_bgr: np.ndarray) -> torch.Tensor:
        tensors = []
        for img in (cad_bgr, real_bgr):
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            resized = cv2.resize(rgb, (self.input_size, self.input_size), interpolation=cv2.INTER_AREA)
            norm = (resized.astype(np.float32) / 255.0 - _IMAGENET_MEAN) / _IMAGENET_STD
            tensors.append(torch.from_numpy(norm).permute(2, 0, 1))
        return torch.stack(tensors, dim=0).to(self.device)

    @torch.inference_mode()
    def compute(
        self,
        cad_crop_bgr: np.ndarray,
        real_crop_bgr: np.ndarray,
        part_mask: np.ndarray,
        ring_mask: np.ndarray,
        assembly_mask: Optional[np.ndarray] = None,
    ) -> DINOv2SignalOutput:
        es = self.eval_size
        if not np.any(part_mask > 0):
            return DINOv2SignalOutput(0.0, 0.0, 0.0, 0.0, 0.0, np.zeros((es, es), dtype=np.float32))

        cad_in, real_in = self._neutralize_outside_assembly(cad_crop_bgr, real_crop_bgr, assembly_mask)

        part_s = cv2.resize(part_mask, (es, es), interpolation=cv2.INTER_NEAREST)
        fg_bool = part_s > 0
        if not np.any(fg_bool):
            fg_bool = cv2.resize(part_mask, (es, es), interpolation=cv2.INTER_AREA) > 0

        ring_s = cv2.resize(ring_mask, (es, es), interpolation=cv2.INTER_NEAREST)
        ring_bool = (ring_s > 0) & (~fg_bool)
        if assembly_mask is not None:
            asm_s = cv2.resize(assembly_mask, (es, es), interpolation=cv2.INTER_NEAREST) > 0
            ring_in_asm = ring_bool & asm_s
            if int(ring_in_asm.sum()) >= 12:
                ring_bool = ring_in_asm

        batch = self._preprocess_pair(cad_in, real_in)
        feats = self.model.forward_features(batch)

        if isinstance(feats, dict):
            patch_tokens = feats["x_norm_patchtokens"]
        else:
            num_prefix = int(getattr(self.model, "num_prefix_tokens", 1))
            patch_tokens = feats[:, num_prefix:, :]

        n_patches = patch_tokens.shape[1]
        grid = int(round(math.sqrt(n_patches)))
        dim = patch_tokens.shape[-1]
        feat_maps = patch_tokens.reshape(2, grid, grid, dim).permute(0, 3, 1, 2)

        up = F.interpolate(feat_maps, size=(es, es), mode="bilinear", align_corners=False)
        up = F.normalize(up, p=2, dim=1)
        cad_f = up[0].permute(1, 2, 0).cpu().numpy()
        real_f = up[1].permute(1, 2, 0).cpu().numpy()

        cos_map = np.sum(cad_f * real_f, axis=-1).astype(np.float32)
        sim_fg = float(cos_map[fg_bool].mean())

        cad_fg_proto = cad_f[fg_bool].mean(axis=0)
        cad_fg_proto /= np.linalg.norm(cad_fg_proto) + 1e-8
        real_fg_proto = real_f[fg_bool].mean(axis=0)
        real_fg_proto /= np.linalg.norm(real_fg_proto) + 1e-8

        if int(ring_bool.sum()) >= 8:
            real_ring_vecs = real_f[ring_bool]
            cad_ring_vecs = cad_f[ring_bool]

            sim_ring_spoof = float(np.dot(real_ring_vecs, cad_fg_proto).mean())
            margin = sim_fg - sim_ring_spoof

            cad_ring_proto = cad_ring_vecs.mean(axis=0)
            cad_ring_proto /= np.linalg.norm(cad_ring_proto) + 1e-8
            real_ring_proto = real_ring_vecs.mean(axis=0)
            real_ring_proto /= np.linalg.norm(real_ring_proto) + 1e-8

            cad_self_contrast = max(0.0, 1.0 - float(np.dot(cad_fg_proto, cad_ring_proto)))
            real_self_contrast = max(0.0, 1.0 - float(np.dot(real_fg_proto, real_ring_proto)))
            self_contrast_ratio = float(
                np.clip(real_self_contrast / max(cad_self_contrast, 0.12), 0.0, 1.0)
            )
        else:
            sim_ring_spoof = 0.0
            margin = max(0.0, sim_fg * 0.5)
            self_contrast_ratio = 1.0

        norm_sim = float(np.clip((sim_fg - 0.10) / 0.65, 0.0, 1.0))
        norm_margin = float(np.clip((margin + 0.05) / 0.35, 0.0, 1.0))
        combined = (self.sim_weight * norm_sim) + (
            self.margin_weight * (0.65 * norm_margin + 0.35 * self_contrast_ratio)
        )
        score = float(np.clip(combined, 0.0, 1.0))

        sim_map_vis = np.clip((cos_map + 1.0) * 0.5, 0.0, 1.0)
        return DINOv2SignalOutput(
            score=score,
            sim_fg=sim_fg,
            sim_ring_spoof=sim_ring_spoof,
            margin=margin,
            self_contrast_ratio=self_contrast_ratio,
            sim_map=sim_map_vis,
        )