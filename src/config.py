"""Global configuration and hyperparameters for Handwriting-Based Dyslexia Screening.

Model architecture: 5-Fold ConvNeXt-Tiny (primary, 768-dim) or ResNet-50 (fallback)
+ Attention Multiple Instance Learning (MIL).
Input: Full-page / sentence handwriting specimens (512x512).
Explainability: Integrated Gradients (stroke attribution) & Grad-CAM (class activation saliency).
"""

import os
from pathlib import Path
import torch


def _resolve_project_root() -> Path:
    if env_root := os.environ.get("PRISM_PROJECT_ROOT", "").strip():
        return Path(env_root).expanduser().resolve()
    if Path("/content/data").exists() or str(Path.cwd()).startswith("/content"):
        return Path("/content")
    return Path(__file__).resolve().parent.parent


# ── Project & data directories ────────────────────────────────────────────────
PROJECT_ROOT = _resolve_project_root()
DATA_ROOT = Path(os.environ.get("PRISM_DATA_ROOT", "").strip() or (PROJECT_ROOT / "data" / "raw"))
MANIFEST_DIR = Path(os.environ.get("PRISM_MANIFEST_DIR", "").strip() or (PROJECT_ROOT / "data" / "manifests"))
MANIFEST_ALL = MANIFEST_DIR / "manifest_all.csv"
MANIFEST_CLEAN = MANIFEST_DIR / "manifest_clean.csv"

# ── Output directories ───────────────────────────────────────────────────────
OUTPUT_DIR = Path(os.environ.get("PRISM_OUTPUT_DIR", "").strip() or (PROJECT_ROOT / "outputs"))
CHECKPOINT_DIR = Path(os.environ.get("PRISM_CHECKPOINT_DIR", "").strip() or (OUTPUT_DIR / "checkpoints"))
REPORTS_DIR = Path(os.environ.get("PRISM_REPORTS_DIR", "").strip() or (OUTPUT_DIR / "reports"))
RUNS_DIR = Path(os.environ.get("PRISM_RUNS_DIR", "").strip() or (OUTPUT_DIR / "runs"))

# ── Reproducibility ──────────────────────────────────────────────────────────
SEED = 42

# ── Device ────────────────────────────────────────────────────────────────────
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ── Image processing ──────────────────────────────────────────────────────────
PAGE_SIZE = (512, 512)          # H, W for page images after resize+pad

# ── Page branch: patch extraction ─────────────────────────────────────────────
PATCH_SIZE = 224
PATCH_STRIDE = 112

# ── Page architecture ────────────────────────────────────────────────────────
BACKBONE = "convnext_tiny"      # Primary deep backbone ("convnext_tiny" | "resnet50")
SUPPORTED_BACKBONES = ("convnext_tiny", "resnet50")
PAGE_ATTENTION_DIM = 128        # Attention MIL projection dimension

# ── Training: page branch ────────────────────────────────────────────────────
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-4
EPOCHS = 20 if torch.cuda.is_available() else 10
BATCH_SIZE = 1                  # Pages processed one at a time (variable patches)
EARLY_STOPPING_PATIENCE = 5

# ── Cross-validation & Ensemble ──────────────────────────────────────────────
K_FOLDS = 5
SCREENING_THRESHOLD = 0.50
USE_D3_IN_TRAIN = False         # Held-out multilingual dataset for external evaluation

# ── Preprocessing ─────────────────────────────────────────────────────────────
REMOVE_RULES = True             # Remove ruling lines via morphological opening
RULE_KERNEL_LENGTH = 50         # Horizontal kernel length for rule removal

# ── Augmentation (training only) ──────────────────────────────────────────────
AUGMENT_ROTATION = 5.0          # Degrees, ± range
AUGMENT_SCALE = (0.9, 1.1)      # Uniform scale range
AUGMENT_BRIGHTNESS = 0.2        # Additive jitter range
AUGMENT_CONTRAST = 0.2          # Multiplicative jitter range

# ── Dataloader ────────────────────────────────────────────────────────────────
NUM_WORKERS = 2 if torch.cuda.is_available() else 0


def checkpoint_prefix_for(backbone_name: str) -> str:
    """Return canonical checkpoint filename prefix for a supported backbone."""
    backbone = (backbone_name or "").lower()
    if backbone == "convnext_tiny":
        return "convnext"
    if backbone == "resnet50":
        return "page"
    raise ValueError(
        f"Unsupported backbone '{backbone_name}'. Supported backbones: {', '.join(SUPPORTED_BACKBONES)}."
    )
