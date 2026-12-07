# Problem Statement 2: Production Architecture for Part Location & Dimension Verification

## 1. Fundamental Physics Constraint (Why Monocular 2D Alone Is Insufficient)

In a single-camera 2D photograph, the apparent pixel width $w_{\text{px}}$ of a physical component of true metric width $W_{\text{mm}}$ scales inversely with camera-to-part depth $Z$:

$$w_{\text{px}} = f_x \cdot \frac{W_{\text{mm}}}{Z}$$

Because scale and depth are coupled in monocular projection, a washer positioned **10% closer to the camera** ($\Delta Z = -0.10 Z$) projects **10% larger** in pixels—mathematically indistinguishable from an oversized component ($\Delta W = +0.10 W$) unless either:
1. All inspected surfaces lie on a **known calibrated plane** at a fixed working distance (Tier 1), or
2. True **metric depth ($Z$)** is captured per pixel via RGB-D, stereo, or structured light and registered against the native 3D CAD mesh (Tier 2).

Accordingly, a production-grade metrology system should be architected in **two selectable tiers** sharing a common digital-twin ingestion, tolerance rules engine, and factory integration backbone.

---

## 2. End-to-End 5-Layer System Architecture

```mermaid
flowchart TD
    subgraph L1[Layer 1: Shop-Floor Acquisition & Calibration]
        A1[PLC Part-in-Place Trigger + Diffuse Polarized LED Dome] --> A2[Calibrated RGB-D / Structured Light / Telecentric Rig]
        A3[ChArUco / Fixture Fiducial Auto-Calibration Check] --> A2
    end

    subgraph L2[Layer 2: Digital Twin & GD&T Ingestion]
        B1[Native 3D CAD .STEP / .STL + Assembly BOM] --> B2[Reference Mesh, Keypoints & Precomputed SDF Field]
        B1 --> B3[GD&T Tolerance Rules DB<br/>Position ±mm · Orientation ±deg · Dimension ±mm]
    end

    subgraph L3[Layer 3: Edge GPU AI & Metrology Pipeline - TensorRT FP16]
        A2 --> C1[Assembly 6DoF Localization<br/>FoundationPose + Multi-Scale Point-to-Plane ICP]
        B2 --> C1
        C1 --> C2[PS1 Presence & Visibility Gate<br/>DINOv2 + SAM 2.1 + Directional Edges]
        C2 -->|ABSENT / OCCLUDED| D1[Skip Metrology -> Emit Presence Defect / Occlusion Tag]
        C2 -->|PRESENT| C3[Per-Part 6DoF Pose Verification<br/>Δx, Δy, Δz mm & Δroll, Δpitch, Δyaw deg]
        C2 -->|PRESENT| C4[Dimensional Verification<br/>Back-Projected Point Cloud -> SDF Deviation & RANSAC Primitives]
    end

    subgraph L4[Layer 4: GD&T Rules & Decision Engine]
        C3 --> D2[Tolerance Comparator & Root-Cause Classifier]
        C4 --> D2
        B3 --> D2
        D2 --> D3[Inspection Verdict: PASS / DRIFT WARNING / FAIL<br/>+ 3D Color-Coded Deviation Heatmap]
    end

    subgraph L5[Layer 5: Factory Integration & MLOps]
        D3 --> E1[OPC-UA / REST -> PLC Reject Diverter & MES Traceability]
        D3 --> E2[Operator HMI / Spatial AR Overlay]
        D3 --> E3[Uncertain / Drift Queue -> Active Learning & SPC Trend Monitor]
    end