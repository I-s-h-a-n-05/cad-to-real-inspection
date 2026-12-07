import json
from pathlib import Path
import cv2
import numpy as np

def audit_case(case_dir: Path):
    print("=" * 75)
    print(f"AUDITING CASE: {case_dir.resolve()}")
    print("=" * 75)

    json_path = case_dir / "0000.json"
    mask_path = case_dir / "Mask_00_00.bmp"
    fg_path = case_dir / "FG_00.png"
    bg_paths = sorted(case_dir.glob("BG_00*.png"))

    with open(json_path, "r", encoding="utf-8") as f:
        raw_json = json.load(f)
    top_key = next(iter(raw_json.keys()))
    parts = raw_json[top_key]
    print(f"[JSON] Top-level key: '{top_key}' | Disk mask: '{mask_path.name}' | Total parts: {len(parts)}")

    fg = cv2.imread(str(fg_path), cv2.IMREAD_UNCHANGED)
    mask_raw = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)
    print(f"[FG  ] {fg_path.name}: shape={fg.shape}, dtype={fg.dtype}")
    print(f"[MASK] {mask_path.name}: shape={mask_raw.shape}, dtype={mask_raw.dtype}")
    for bg_p in bg_paths:
        bg = cv2.imread(str(bg_p), cv2.IMREAD_UNCHANGED)
        print(f"[REAL] {bg_p.name}: shape={bg.shape}, dtype={bg.dtype}")

    if mask_raw.ndim == 2:
        mask = mask_raw
        print("[MASK] Single-channel grayscale mask detected.")
    else:
        for ch_idx, ch_name in enumerate(["B", "G", "R", "A"][:mask_raw.shape[2]]):
            uniq = np.unique(mask_raw[:, :, ch_idx])
            print(f"[MASK] Channel {ch_name}: {len(uniq)} unique values | min={uniq.min()}, max={uniq.max()} | sample={uniq[:10]}")
        if mask_raw.shape[2] >= 3 and np.array_equal(mask_raw[:, :, 0], mask_raw[:, :, 1]) and np.array_equal(mask_raw[:, :, 1], mask_raw[:, :, 2]):
            print("[MASK] B == G == R confirmed. Using channel 0 as stencil map.")
            mask = mask_raw[:, :, 0]
        else:
            print("[MASK] WARNING: Channels differ! Inspect channel outputs above to pick the exact stencil channel.")
            mask = mask_raw[:, :, 2]

    unique_mask_vals = set(int(v) for v in np.unique(mask)) - {0}
    json_vals = {int(p["StencilValue"]): p["Name"] for p in parts}
    orphaned_in_mask = unique_mask_vals - set(json_vals.keys())
    print(f"[CHECK] Unique non-zero mask IDs: {len(unique_mask_vals)} | Orphaned IDs not in JSON: {orphaned_in_mask}")

    total_px = mask.shape[0] * mask.shape[1]
    occluded = []
    visible = []

    print("\n--- Per-Part Footprint Audit ---")
    for p in parts:
        sv = int(p["StencilValue"])
        name = p["Name"]
        ys, xs = np.where(mask == sv)
        area = len(ys)
        if area == 0:
            occluded.append((sv, name))
            continue
        h_box = int(ys.max() - ys.min() + 1)
        w_box = int(xs.max() - xs.min() + 1)
        pct = (area / total_px) * 100.0
        tier = "MACRO" if pct >= 1.0 else ("MEDIUM" if pct >= 0.05 else "SMALL")
        visible.append((sv, name, area, w_box, h_box, pct, tier))
        print(f"  ID {sv:2d} | {tier:6s} | px={area:8d} ({pct:5.3f}%) | bbox={w_box:4d}x{h_box:4d} | {name}")

    print(f"\n[SUMMARY] Visible: {len(visible)} | Occluded (0 px): {len(occluded)}")
    if occluded:
        print("  Occluded parts:", occluded)

    fg_gray = cv2.cvtColor(fg[:, :, :3], cv2.COLOR_BGR2GRAY)
    fg_edges = cv2.Canny(fg_gray, 50, 150).astype(np.float32)
    print("\n--- Rough Global Shift Estimate (FG vs Real) ---")
    for bg_p in bg_paths:
        bg = cv2.imread(str(bg_p), cv2.IMREAD_COLOR)
        if bg.shape[:2] != fg_gray.shape[:2]:
            print(f"  {bg_p.name}: RESOLUTION MISMATCH ({bg.shape[:2]} vs {fg_gray.shape[:2]}) -> Homography/Scaling REQUIRED")
            continue
        bg_edges = cv2.Canny(cv2.cvtColor(bg, cv2.COLOR_BGR2GRAY), 50, 150).astype(np.float32)
        (dx, dy), response = cv2.phaseCorrelate(fg_edges, bg_edges)
        print(f"  {bg_p.name}: shift=(dx={dx:+.2f}px, dy={dy:+.2f}px), response={response:.4f}")

if __name__ == "__main__":
    root = Path(".")
    audit_case(root)
    audit_case(root / "TestCase2")
