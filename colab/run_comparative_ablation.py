"""Colab/local execution script for ConvNeXt-Tiny vs. ResNet-50 comparative ablation study."""

import json
from pathlib import Path
import shutil
import zipfile

from torch.utils.data import DataLoader

from src import config, evaluate
from src.data_loaders import PageDataset, _page_collate_fn, get_d3_data, load_manifest
from src.train import run_page_training

try:
    from IPython.display import Markdown, display
except ImportError:
    Markdown = None

    def display(obj):
        print(obj)

try:
    from google.colab import files as colab_files
except ImportError:
    colab_files = None


def _format_pct(value) -> str:
    return f"{value * 100:.2f}%" if isinstance(value, (int, float)) else "N/A"


def _format_metric(value) -> str:
    if isinstance(value, (int, float)) and value == value:  # excludes NaN
        return f"{value:.4f}"
    return "N/A"


def run_comparative_benchmark():
    print("=" * 70)
    print("COMPARATIVE ABLATION: RESNET-50 vs. CONVNEXT-TINY vs. HYBRID ENSEMBLE")
    print("⚠️  SCREENING TOOL, NOT A DIAGNOSTIC INSTRUMENT")
    print("=" * 70)

    # 1. Train ConvNeXt-Tiny across 5 grouped folds
    conv_run_dir = config.RUNS_DIR / "cp4_convnext"
    print("\nTraining ConvNeXt-Tiny (768-dim features + LayerNorm) across 5 folds...")
    conv_summary, _ = run_page_training(
        run_dir=conv_run_dir,
        backbone="convnext_tiny",
        ckpt_prefix="convnext",
    )

    # 2. Load 5-fold ResNet-50 (fallback) and ConvNeXt-Tiny (primary) checkpoints
    resnet_models = evaluate.load_ensemble_models("resnet50", checkpoint_dir=config.CHECKPOINT_DIR)
    convnext_models = evaluate.load_ensemble_models("convnext_tiny", checkpoint_dir=config.CHECKPOINT_DIR)
    print(f"\nLoaded {len(resnet_models)} ResNet-50 models and {len(convnext_models)} ConvNeXt-Tiny models.")

    # 3. Evaluate on held-out multilingual D3
    manifest_df = load_manifest()
    d3_df = get_d3_data(manifest_df)
    d3_loader = DataLoader(
        PageDataset(d3_df, augment_flag=False),
        batch_size=1,
        shuffle=False,
        collate_fn=_page_collate_fn,
    )

    m_resnet = {"roc_auc": float("nan"), "pr_auc": float("nan"), "sensitivity": float("nan"), "specificity": float("nan")}
    m_convnext = {"roc_auc": float("nan"), "pr_auc": float("nan"), "sensitivity": float("nan"), "specificity": float("nan")}
    m_hybrid = {"roc_auc": float("nan"), "pr_auc": float("nan"), "sensitivity": float("nan"), "specificity": float("nan")}

    if len(d3_df) > 0:
        res_eval = evaluate.evaluate_ensemble_on_loader(resnet_models, d3_loader) if resnet_models else None
        conv_eval = evaluate.evaluate_ensemble_on_loader(convnext_models, d3_loader) if convnext_models else None

        if res_eval:
            m_resnet = res_eval["metrics"]
        if conv_eval:
            m_convnext = conv_eval["metrics"]
        if res_eval and conv_eval:
            hybrid_probs = [
                0.5 * p_r + 0.5 * p_c
                for p_r, p_c in zip(res_eval["probabilities"], conv_eval["probabilities"])
            ]
            m_hybrid = evaluate.compute_metrics(res_eval["labels"], hybrid_probs)

    # Load ResNet-50 CV accuracy if available; never fabricate a fallback constant
    resnet_cv_path = config.RUNS_DIR / "cp4_resnet50" / "summary.json"
    if not resnet_cv_path.exists():
        resnet_cv_path = config.RUNS_DIR / "cp4_page" / "summary.json"
    resnet_cv_acc = None
    if resnet_cv_path.exists():
        with open(resnet_cv_path, encoding="utf-8") as f:
            resnet_cv_acc = json.load(f).get("mean_metrics", {}).get("accuracy")

    conv_cv_acc = conv_summary.get("mean_metrics", {}).get("accuracy")

    # 4. Generate Comparative Markdown Report
    report_md = f"""# Comparative Ablation Study: ResNet-50 vs. ConvNeXt-Tiny vs. Cross-Backbone Ensemble

> ⚠️ **SCREENING TOOL DISCLAIMER**:
> This is strictly an experimental screening tool, NOT a diagnostic instrument. It provides risk estimations for research/educational screening and should never substitute professional clinical diagnosis.

---

## 1. Architecture Comparison
- **ResNet-50 (Fallback Baseline)**: Deep residual CNN ($D=2048$) with BatchNorm and residual connections.
- **ConvNeXt-Tiny (Primary Backbone)**: Modern ConvNet ($D=768$) with $7 \\times 7$ depthwise convolutions, inverted bottlenecks, and **LayerNorm** suited to batch-size-1 Attention MIL.
- **Cross-Backbone Hybrid Ensemble**: Soft voting blending:
  $$\\hat{{P}}_{{\\text{{hybrid}}}} = 0.5 \\cdot \\hat{{P}}_{{\\text{{ResNet-50}}}} + 0.5 \\cdot \\hat{{P}}_{{\\text{{ConvNeXt-Tiny}}}}$$

---

## 2. Quantitative Results Comparison Table

| Model / Architecture | Feature Dim ($D$) | Normalization | D2 5-Fold CV Accuracy | Held-Out D3 ROC-AUC | Held-Out D3 PR-AUC | Held-Out D3 Sensitivity | Held-Out D3 Specificity |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **ResNet-50 (5-Fold Ensemble)** | 2048 | BatchNorm | **{_format_pct(resnet_cv_acc)}** | {_format_metric(m_resnet['roc_auc'])} | {_format_metric(m_resnet['pr_auc'])} | {_format_pct(m_resnet['sensitivity'])} | {_format_pct(m_resnet['specificity'])} |
| **ConvNeXt-Tiny (5-Fold Ensemble)** | 768 | LayerNorm | **{_format_pct(conv_cv_acc)}** | {_format_metric(m_convnext['roc_auc'])} | {_format_metric(m_convnext['pr_auc'])} | {_format_pct(m_convnext['sensitivity'])} | {_format_pct(m_convnext['specificity'])} |
| **Cross-Backbone Hybrid Ensemble** | — | Hybrid | N/A | **{_format_metric(m_hybrid['roc_auc'])}** | **{_format_metric(m_hybrid['pr_auc'])}** | **{_format_pct(m_hybrid['sensitivity'])}** | **{_format_pct(m_hybrid['specificity'])}** |
"""

    report_path = config.REPORTS_DIR / "comparative_ablation.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report_md)

    display(Markdown(report_md) if Markdown else report_md)

    # 5. Package checkpoints, runs, and reports into output archive
    zip_path = config.OUTPUT_DIR / "comparative_models_and_checkpoints.zip"
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"\nPackaging artifacts into {zip_path}...")
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zipf:
        if config.CHECKPOINT_DIR.exists():
            for ckpt in config.CHECKPOINT_DIR.glob("*.pt"):
                zipf.write(ckpt, arcname=f"checkpoints/{ckpt.name}")
        if config.RUNS_DIR.exists():
            for r_file in config.RUNS_DIR.rglob("*"):
                if r_file.is_file():
                    zipf.write(r_file, arcname=f"runs/{r_file.relative_to(config.RUNS_DIR)}")
        if config.REPORTS_DIR.exists():
            for rep in config.REPORTS_DIR.glob("*.md"):
                zipf.write(rep, arcname=f"reports/{rep.name}")

    print(f"Created archive ({zip_path.stat().st_size / (1024 * 1024):.2f} MB)")
    drive_dir = Path("/content/drive/MyDrive")
    if drive_dir.exists():
        shutil.copy(zip_path, drive_dir / zip_path.name)
        print(f"Saved backup to {drive_dir / zip_path.name}")

    if colab_files is not None:
        colab_files.download(str(zip_path))


if __name__ == "__main__":
    run_comparative_benchmark()
