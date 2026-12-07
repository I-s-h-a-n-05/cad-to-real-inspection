"""
Production CLI for Zero-Shot CAD-to-Real Assembly Part Presence Inspection.

Examples:
  Single image:
    python run_inspection.py --case "path/to/AI_sample_CAD" --real BG_00_TestImage.png --out outputs/

  Full case folder:
    python run_inspection.py --case "path/to/AI_sample_CAD" --out outputs/
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.alignment import align_cad_to_real
from src.inspector import InspectionReport, MultiSignalInspector, PartStatus
from src.schema import load_case, load_config, load_image_bgr_and_alpha
from src.visualizer import render_executive_3panel


def _print_executive_summary(report: InspectionReport, elapsed: float) -> None:
    c = report.counts
    verdict = "PASS" if report.overall_pass else "FAIL"
    print("=" * 96)
    print(
        f"[{verdict}] {report.case_name} / {report.real_image_name}  |  "
        f"Present={c['PRESENT']}  Absent={c['ABSENT']}  Uncertain={c['UNCERTAIN']}  "
        f"Occluded={c['OCCLUDED_IN_VIEW']}  |  {elapsed:.2f}s"
    )
    print("-" * 96)
    flagged = [p for p in report.parts if p.status in (PartStatus.ABSENT, PartStatus.UNCERTAIN)]
    if flagged:
        print("Flagged Parts:")
        for p in sorted(flagged, key=lambda x: x.confidence):
            print(
                f"  - ID {p.stencil_value:>2} | {p.status.value:<9} | "
                f"Conf={p.confidence:.3f} (D={p.score_dinov2:.2f}, S={p.score_sam2:.2f}, E={p.score_edge:.2f}) | {p.name}"
            )
    else:
        print("All visible CAD components verified PRESENT.")


def main() -> None:
    parser = argparse.ArgumentParser(description="CAD-to-Real Zero-Shot Component Inspection CLI.")
    parser.add_argument("--case", type=Path, required=True, help="Path to inspection case folder.")
    parser.add_argument("--real", type=str, default=None, help="Specific real image filename (omit to run all).")
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs" / "default.yaml")
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "outputs")
    parser.add_argument("--dpi", type=int, default=300, help="Output DPI for 3-panel executive figure.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    case = load_case(args.case, cfg)
    inspector = MultiSignalInspector(cfg)

    targets = [args.case / args.real] if args.real else case.real_paths
    out_dir = args.out / case.case_dir.name
    out_dir.mkdir(parents=True, exist_ok=True)

    for real_path in targets:
        if not real_path.exists():
            raise FileNotFoundError(f"Real image not found: {real_path}")

        t0 = time.perf_counter()
        real_bgr, _ = load_image_bgr_and_alpha(real_path)
        alignment = align_cad_to_real(case, real_bgr, cfg)
        report = inspector.inspect(
            case=case,
            real_bgr=real_bgr,
            alignment=alignment,
            real_image_name=real_path.name,
            keep_debug_artifacts=True,
        )

        panel_path = out_dir / f"{real_path.stem}_inspection_panel.png"
        json_path = out_dir / f"{real_path.stem}_report.json"

        render_executive_3panel(
            real_bgr=real_bgr,
            alignment=alignment,
            report=report,
            save_path=panel_path,
            dpi=args.dpi,
        )
        with json_path.open("w", encoding="utf-8") as f:
            json.dump(report.to_dict(), f, indent=2)

        elapsed = time.perf_counter() - t0
        _print_executive_summary(report, elapsed)
        print(f"Saved 3-panel screenshot -> {panel_path}")
        print(f"Saved JSON report        -> {json_path}\n")


if __name__ == "__main__":
    main()