# Google Colab Setup & Training Guide

> ⚠️ **SCREENING TOOL DISCLAIMER**: This is an experimental screening tool, not a diagnostic instrument. It should NEVER be used as a substitute for professional clinical diagnosis by qualified medical or educational specialists.

---

## Files & Resources

| Resource | Description | Location |
|---|---|---|
| **`Dyslexia_Screening_Colab.ipynb`** | Self-contained Colab notebook generated from canonical `src/` modules | `colab/` |
| **`run_comparative_ablation.py`** | Optional ResNet-50 vs. ConvNeXt-Tiny vs. Hybrid ablation benchmark | `colab/` |
| **`dyslexia_screening_data.zip`** | Separately supplied dataset archive (`data/manifests/`, `data/raw/`) | Google Drive (`MyDrive/`) |

---

## Quick Step-by-Step Instructions

1. **Upload the Dataset to Google Drive:** Place `dyslexia_screening_data.zip` in `MyDrive/`.
2. **Open in Google Colab:** Upload `colab/Dyslexia_Screening_Colab.ipynb` and select a GPU runtime (**Runtime -> Change runtime type -> T4 GPU**).
3. **Run the Notebook:**
   - Extracts the dataset and writes the canonical `src/` modules.
   - Runs CP0 (manifest audit), CP1 (preprocessing verification), and CP2 (grouped 5-fold splits with zero writer overlap).
   - Trains 5-fold **ConvNeXt-Tiny + Attention MIL** (`convnext_fold0_best.pt` – `convnext_fold4_best.pt`) in CP3.
   - Evaluates held-out D3, background shortcut audit, and Integrated Gradients in CP4.
   - Optionally runs the ResNet-50 fallback and comparative ablation in CP5.
4. **Place Checkpoints Locally:** Save `convnext_fold0_best.pt` through `convnext_fold4_best.pt` under `outputs/checkpoints/`.

## Regenerating the Notebook

`colab/build_notebook.py` builds the notebook directly from `src/` so notebook modules stay synchronized with the codebase:

```powershell
python colab/build_notebook.py --output colab/Dyslexia_Screening_Colab.ipynb
```
