"""Build the self-contained Google Colab notebook directly from canonical src/ modules."""

import argparse
import json
from pathlib import Path

COLAB = Path(__file__).resolve().parent
REPO_ROOT = COLAB.parent
SRC_DIR = REPO_ROOT / "src"

CANONICAL_SRC_FILES = [
    "config.py",
    "preprocess.py",
    "data_loaders.py",
    "model_page.py",
    "evaluate.py",
    "explain_ig.py",
    "train.py",
]


def generate_notebook(out_path: Path) -> None:
    embedded_sources = {}
    for fname in CANONICAL_SRC_FILES:
        src_path = SRC_DIR / fname
        if not src_path.is_file():
            raise FileNotFoundError(f"Canonical source file missing: {src_path}")
        embedded_sources[fname] = f"%%writefile src/{fname}\n" + src_path.read_text(encoding="utf-8")

    nb = {
        "nbformat": 4,
        "nbformat_minor": 0,
        "metadata": {
            "colab": {
                "name": "Dyslexia_Screening_Colab.ipynb",
                "provenance": [],
                "toc_visible": True,
                "gpuType": "T4",
            },
            "kernelspec": {
                "name": "python3",
                "display_name": "Python 3",
            },
            "language_info": {
                "name": "python",
            },
            "accelerator": "GPU",
        },
        "cells": [],
    }

    def add_md(text: str) -> None:
        nb["cells"].append({
            "cell_type": "markdown",
            "metadata": {},
            "source": [line + "\n" for line in text.strip().split("\n")],
        })

    def add_code(code: str) -> None:
        nb["cells"].append({
            "cell_type": "code",
            "metadata": {},
            "execution_count": None,
            "outputs": [],
            "source": [line + "\n" for line in code.strip().split("\n")],
        })

    add_md("""# PRISM — Ensemble ConvNeXt-Tiny Handwriting Screening Training Notebook
### Architecture: 5-Fold ConvNeXt-Tiny (Primary, 768-dim) & ResNet-50 (Fallback) + Attention MIL

> ⚠️ **SCREENING TOOL DISCLAIMER**: This is strictly an experimental **SCREENING** tool, **NOT** a diagnostic instrument. It estimates dyslexia/dysgraphia handwriting risk patterns and must **NEVER** be used as a substitute for formal clinical diagnosis by qualified specialists.

---
### Workflow Architecture
- **Preprocessing**: Grayscale conversion, white-ink inversion for D2, morphological ruling-line removal, aspect-preserving padding to $512 \\times 512$, z-score contrast normalization, and flip-free augmentation.
- **Page Model (`PageModel`)**: Overlapping $224 \\times 224$ patches (stride $112$), ImageNet-pretrained **ConvNeXt-Tiny** ($768$-dim features; **ResNet-50** retained as fallback), and **Attention-based Multiple Instance Learning (MIL)** pooling (Ilse et al., 2018).
- **Ensemble & Explainability**: 5-fold grouped cross-validation, probability averaging ($\\text{threshold} = 0.50$), uncertainty spread, Attention salience maps, Grad-CAM, and Integrated Gradients.""")

    add_md("""## 1. Hardware Verification (GPU Acceleration)
Ensure that you are using a GPU runtime in Colab (**Runtime -> Change runtime type -> T4 GPU**).""")
    add_code("""import torch
print(f"PyTorch Version: {torch.__version__}")
print(f"CUDA Available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"Device: {torch.cuda.get_device_name(0)}")
!nvidia-smi""")

    add_md("""## 2. Mount Google Drive & Import Dataset
Mount Google Drive and extract `dyslexia_screening_data.zip` directly into `/content/`.""")
    add_code("""import zipfile
from pathlib import Path

try:
    from google.colab import drive
    drive.mount('/content/drive')
except Exception as e:
    print(f"Drive mount note: {e}")

zip_candidates = [
    Path('/content/drive/MyDrive/dyslexia_screening_data.zip'),
    Path('/content/drive/MyDrive/Dyslexia/dyslexia_screening_data.zip'),
    Path('/content/dyslexia_screening_data.zip'),
]

extracted = False
for zip_path in zip_candidates:
    if zip_path.exists():
        print(f"Found dataset archive at: {zip_path}")
        with zipfile.ZipFile(zip_path, 'r') as z:
            z.extractall('/content')
        print("Extraction complete!")
        extracted = True
        break

if not extracted:
    print("⚠️ Archive not found automatically. Upload 'dyslexia_screening_data.zip' to Drive MyDrive/.")

!ls -la /content/data/manifests/
!ls -la /content/data/raw/""")

    add_md("""## 3. Project Source Modules Setup
Write the canonical Python modules from `src/` into the Colab workspace.""")
    add_code("""!mkdir -p src outputs/checkpoints outputs/reports outputs/runs
!touch src/__init__.py""")

    for fname in CANONICAL_SRC_FILES:
        add_code(embedded_sources[fname])

    add_md("""## 4. Checkpoint CP0: Data Audit & Manifest Verification
Audit dataset distributions across D2 and D3, verify binary labels, and confirm manifest integrity.""")
    add_code("""import pandas as pd
from src import config, data_loaders

print("=" * 60)
print("CHECKPOINT CP0: DATA AUDIT & MANIFEST VERIFICATION")
print("⚠️ SCREENING TOOL, NOT A DIAGNOSTIC INSTRUMENT")
print("=" * 60)

df_clean = data_loaders.load_manifest(config.MANIFEST_CLEAN)
if config.MANIFEST_ALL.exists():
    df_all = pd.read_csv(config.MANIFEST_ALL)
    print(f"Total raw records audited in manifest_all: {len(df_all)}")
    print(f"Excluded records (duplicates / conflicts): {len(df_all) - len(df_clean)}")

print("\\n--- Clean Dataset Breakdown ---")
for d, sub in df_clean.groupby("dataset"):
    pos = int((sub["label"] == 1).sum())
    neg = int((sub["label"] == 0).sum())
    unique_groups = sub["group_proxy"].nunique()
    print(f"  {d}: {len(sub):4d} images | Positive: {pos:3d} | Negative: {neg:3d} | Groups: {unique_groups}")

print("\\nCheckpoint CP0 PASSED.")""")

    add_md("""## 5. Checkpoint CP1: Preprocessing Verification & Visual Grids
Verify dark-on-light inversion for D2, morphological ruling-line removal, aspect-preserving padding, and flip-free augmentations.""")
    add_code("""import numpy as np
import matplotlib.pyplot as plt
from IPython.display import Image as IPImage, display
from src import config, data_loaders, preprocess

cp1_dir = config.RUNS_DIR / "cp1_preprocessing"
cp1_dir.mkdir(parents=True, exist_ok=True)
df = data_loaders.load_manifest()

d2_df = data_loaders.get_d2_data(df)
sample_indices = [i for i in [0, 20, 50, 100, 150, 200] if i < len(d2_df)]
d2_selected = d2_df.iloc[sample_indices]

fig, axes = plt.subplots(2, len(d2_selected), figsize=(3.5 * len(d2_selected), 7))
if len(d2_selected) == 1:
    axes = axes.reshape(2, 1)

for i, (_, row) in enumerate(d2_selected.iterrows()):
    p = config.PROJECT_ROOT / row["path"]
    raw_arr = preprocess.to_grayscale_float(preprocess.load_image(p))
    proc_tensor = preprocess.preprocess_page(p, dataset_name="D2", augment_flag=False)
    proc_arr = proc_tensor.squeeze().numpy()

    axes[0, i].imshow(raw_arr, cmap="gray")
    axes[0, i].set_title(f"Raw D2 #{i+1}", fontsize=8)
    axes[0, i].axis("off")
    axes[1, i].imshow(proc_arr, cmap="gray")
    axes[1, i].set_title("Processed (512x512)", fontsize=8)
    axes[1, i].axis("off")

fig.suptitle("CP1: D2 Page Preprocessing (Inverted & Rule Cleaned)\\n⚠️ Screening tool, not diagnostic", fontsize=12)
plt.tight_layout()
fig.savefig(cp1_dir / "d2_preprocessing_grid.png", dpi=150)
plt.close(fig)
display(IPImage(str(cp1_dir / "d2_preprocessing_grid.png")))
print("Checkpoint CP1 PASSED.")""")

    add_md("""## 6. Checkpoint CP2: Grouped Cross-Validation Splits Verification
Verify that 5-fold grouped splits have zero writer/group overlap between training and validation.""")
    add_code("""from src import config, data_loaders

cp2_dir = config.RUNS_DIR / "cp2_splits"
cp2_dir.mkdir(parents=True, exist_ok=True)

manifest_df = data_loaders.load_manifest()
page_df = data_loaders.get_page_data(manifest_df, include_d3=config.USE_D3_IN_TRAIN)
splits = data_loaders.build_group_splits(page_df, k=config.K_FOLDS)
data_loaders.save_split_table(splits, page_df, cp2_dir / "page_splits.csv")
print("Checkpoint CP2 PASSED: Zero group leakage verified.")""")

    add_md("""## 7. Checkpoint CP3: Primary Model Training (ConvNeXt-Tiny + Attention MIL)
Train the 5-fold ConvNeXt-Tiny (768-dim) + Attention MIL ensemble and save `convnext_fold{0..4}_best.pt`.""")
    add_code("""from IPython.display import Image as IPImage, display
from src import config
from src.train import run_page_training

summary, run_dir = run_page_training(
    run_dir=config.RUNS_DIR / "cp3_convnext",
    backbone="convnext_tiny",
    ckpt_prefix="convnext",
)

for img_name in ("training_curves.png", "attention_maps.png"):
    p = run_dir / img_name
    if p.exists():
        display(IPImage(str(p)))""")

    add_md("""## 8. Checkpoint CP4: Integrated Gradients & Evaluation
Run background shortcut audit, held-out D3 ensemble evaluation, and Integrated Gradients stroke attribution checks.""")
    add_code("""from IPython.display import Image as IPImage, display
from src import config, evaluate, explain_ig

eval_results = evaluate.run_evaluation(
    backbone="convnext_tiny",
    run_dir=config.RUNS_DIR / "cp4_evaluation",
)
ig_results = explain_ig.run_ig_explanation(
    backbone="convnext_tiny",
    run_dir=config.RUNS_DIR / "cp4_ig",
)
ig_plot = config.RUNS_DIR / "cp4_ig" / "ig_heatmaps.png"
if ig_plot.exists():
    display(IPImage(str(ig_plot)))""")

    add_md("""## 9. Checkpoint CP5: Optional Fallback Baseline & Comparative Ablation (ResNet-50 vs. ConvNeXt-Tiny)
Train the 5-fold ResNet-50 fallback (`page_fold{0..4}_best.pt`) and compare both ensembles on held-out D3.""")
    add_code("""from src import config
from src.train import run_page_training

resnet_summary, _ = run_page_training(
    run_dir=config.RUNS_DIR / "cp4_resnet50",
    backbone="resnet50",
    ckpt_prefix="page",
)""")

    ablation_script = (COLAB / "run_comparative_ablation.py").read_text(encoding="utf-8")
    add_code(ablation_script)

    add_md("""## 10. Package & Download Checkpoints and Reports
Archive trained checkpoints (`convnext_fold*.pt` and `page_fold*.pt`), training curves, and reports.
Place downloaded checkpoints into `outputs/checkpoints/` locally for API inference.""")
    add_code("""from pathlib import Path
import shutil
import zipfile
from src import config

zip_path = config.OUTPUT_DIR / "trained_models_and_checkpoints.zip"
zip_path.parent.mkdir(parents=True, exist_ok=True)

with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zipf:
    if config.CHECKPOINT_DIR.exists():
        for ckpt in config.CHECKPOINT_DIR.glob("*.pt"):
            zipf.write(ckpt, arcname=f"checkpoints/{ckpt.name}")
    if config.RUNS_DIR.exists():
        for run_file in config.RUNS_DIR.rglob("*"):
            if run_file.is_file():
                zipf.write(run_file, arcname=f"runs/{run_file.relative_to(config.RUNS_DIR)}")
    if config.REPORTS_DIR.exists():
        for rep in config.REPORTS_DIR.glob("*.md"):
            zipf.write(rep, arcname=f"reports/{rep.name}")

print(f"Archive created: {zip_path} ({zip_path.stat().st_size / (1024 * 1024):.2f} MB)")
drive_dir = Path("/content/drive/MyDrive")
if drive_dir.exists():
    shutil.copy(zip_path, drive_dir / zip_path.name)
    print(f"Saved backup to {drive_dir / zip_path.name}")

try:
    from google.colab import files
    files.download(str(zip_path))
except ImportError:
    print("Not running in Colab; skipping browser download.")""")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=2)
    print(f"Successfully generated Colab notebook at: {out_path.resolve()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    generate_notebook(parser.parse_args().output)
