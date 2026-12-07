# Zero-Shot CAD-to-Real Assembly Component Inspection

A zero-shot computer vision pipeline that verifies whether every visible component defined in a CAD assembly blueprint (`FG_00.png`, `Mask_00_00.bmp`, `0000.json`) is physically **PRESENT** or **ABSENT** in a real-world photograph (`BG_00*.png`)—requiring **no training data**, **no per-part templates**, and **no golden real reference photo**.

> **Problem Statement 2 (Location & Dimension Verification Architecture):** See [`docs/architecture_ps2.md`](docs/architecture_ps2.md) for the full two-tier calibrated 2D / 3D digital-twin metrology architecture (FoundationPose + ICP + SDF Point-to-Mesh Deviation + GD&T Rules Engine + Edge TensorRT latency budget).

---

## Visual Inspection Results

![Executive 3-Panel Inspection Output](outputs/AI_sample_CAD/BG_00_TestImage_inspection_panel.png)

*300-DPI 3-panel executive output on `AI_sample_CAD / BG_00_TestImage.png`: CAD Reference blueprint (left), Real photograph overlay highlighting verified components in green and missing components with diagonal crimson hatching and callout pills (center), and QA executive summary table (right).*

---

## System Architecture

```mermaid
flowchart LR
    A[CAD Inputs<br/>FG_00.png + Mask_00_00.bmp + 0000.json] --> B[Dynamic Schema Loader<br/>Channel-R Stencil Decode<br/>Bleed-Cleaned ROIs]
    C[Real Photograph<br/>BG_00*.png] --> D[Cross-Domain Alignment<br/>Orientation-Aware Chamfer<br/>+ Sobel ECC + INTER_NEAREST Warp]
    B --> D
    D --> E[Occlusion & Sliver Guard<br/>0px / r < 2.5px -> OCCLUDED_IN_VIEW]
    E --> F[Native-Res Adaptive ROI Crops<br/>Part Mask M_i + Local Ring R_i]
    F --> G1[Signal 1: DINOv2 ViT-S/14<br/>Dense Patch Cosine + Ring Margin]
    F --> G2[Signal 2: SAM 2.1<br/>Pos/Neg Prompted Mask IoU & BF1]
    F --> G3[Signal 3: Directional Edges<br/>Shared-Border Exclusion + Deep Core]
    G1 --> H[Tier-Weighted Fusion<br/>+ Empty-Void Consistency Gate]
    G2 --> H
    G3 --> H
    H --> I[300-DPI 3-Panel Report<br/>+ JSON Audit + Streamlit UI]