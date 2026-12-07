"""Command-line inference entry point for PRISM handwriting screening."""

import argparse
import json
from pathlib import Path

from src import config
from src.report_generator import generate_screening_pdf
from src.screening_engine import DyslexiaScreeningEngine


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run PRISM handwriting screening inference on a page/sentence image."
    )
    parser.add_argument("--image", required=True, type=Path, help="Path to handwriting image.")
    parser.add_argument(
        "--backbone",
        default=config.BACKBONE,
        choices=config.SUPPORTED_BACKBONES,
        help="Primary backbone to load ('convnext_tiny' or 'resnet50').",
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=None,
        help="Directory containing fold checkpoints (defaults to config.CHECKPOINT_DIR).",
    )
    parser.add_argument("--pdf", type=Path, default=None, help="Optional output PDF report path.")
    parser.add_argument("--student-id", default="Anonymous Student", help="Student ID for PDF report.")
    parser.add_argument("--examiner-name", default="Educational Specialist", help="Examiner name for PDF report.")
    parser.add_argument("--json", action="store_true", help="Print JSON summary to stdout.")
    args = parser.parse_args()

    if not args.image.is_file():
        raise FileNotFoundError(f"Input image not found: {args.image}")

    engine = DyslexiaScreeningEngine(backbone=args.backbone, checkpoint_dir=args.checkpoint_dir)
    result = engine.predict_page(args.image)

    if args.pdf:
        args.pdf.parent.mkdir(parents=True, exist_ok=True)
        generate_screening_pdf(
            result,
            args.image,
            student_id=args.student_id,
            examiner_name=args.examiner_name,
            output_path=args.pdf,
        )

    summary = {
        "backbone": result["backbone"],
        "models_in_ensemble": result["models_in_ensemble"],
        "risk_score": round(float(result["risk_score"]), 4),
        "risk_percentage": result["risk_percentage"],
        "risk_category": result["risk_category"],
        "screening_classification": result["screening_classification"],
        "uncertainty_band": result["uncertainty_band"],
        "per_fold_predictions": result["per_fold_predictions"],
        "ink_mass_fraction": result.get("ink_mass_fraction"),
        "disclaimer": result["disclaimer"],
    }
    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        print(f"Backbone:       {summary['backbone']} ({summary['models_in_ensemble']} folds)")
        print(f"Risk Score:     {summary['risk_percentage']:.1f}% ({summary['risk_category']})")
        print(f"Fold Range:     {summary['uncertainty_band']['low']*100:.1f}% - {summary['uncertainty_band']['high']*100:.1f}%")
        print(f"Classification: {summary['screening_classification']}")
        print(summary["disclaimer"])


if __name__ == "__main__":
    main()
