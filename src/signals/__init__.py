"""Multi-signal Sim-to-Real presence detection extractors."""

from src.signals.dinov2_signal import DINOv2Signal, DINOv2SignalOutput
from src.signals.edge_signal import EdgeSignal, EdgeSignalOutput
from src.signals.sam2_signal import SAM2Signal, SAM2SignalOutput

__all__ = [
    "DINOv2Signal",
    "DINOv2SignalOutput",
    "SAM2Signal",
    "SAM2SignalOutput",
    "EdgeSignal",
    "EdgeSignalOutput",
]