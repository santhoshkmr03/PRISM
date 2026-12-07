"""Integrated Gradients and ink-stroke attribution utilities for PageModel screening & validation."""

from datetime import datetime
import json
from pathlib import Path
from typing import Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from src import config


def integrated_gradients(
    model,
    input_tensor: torch.Tensor,
    baseline: Optional[torch.Tensor] = None,
    steps: int = 50,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """Compute Integrated Gradients attribution for a page tensor (1, H, W) without Captum."""
    target_device = device or config.DEVICE
    if baseline is None:
        baseline = torch.zeros_like(input_tensor)

    input_t = input_tensor.to(target_device)
    base_t = baseline.to(target_device)
    diff = input_t - base_t

    model.eval()
    alphas = torch.linspace(0.0, 1.0, max(steps, 1) + 1, device=target_device)
    accum_grads = torch.zeros_like(input_t)

    for alpha in alphas:
        scaled = (base_t + alpha * diff).detach().requires_grad_(True)
        output = model(scaled)
        if isinstance(output, tuple):
            output = output[0]
        output = output.squeeze()
        output.backward()
        if scaled.grad is not None:
            accum_grads += scaled.grad.detach()

    avg_grad = (accum_grads / len(alphas)).cpu()
    return avg_grad * diff.cpu()


def compute_ink_mask(image_array: np.ndarray, threshold: Optional[float] = None) -> np.ndarray:
    """Create a binary mask of ink pixels using adaptive luminance thresholding."""
    if threshold is None:
        mu = float(np.mean(image_array))
        std = float(np.std(image_array))
        threshold = max(mu - 0.5 * std, 0.2)
    mask = (image_array < threshold).astype(np.float32)
    if mask.sum() == 0:
        mask = (image_array < np.percentile(image_array, 25)).astype(np.float32)
    return mask


def compute_ink_mass_fraction(attribution_map: np.ndarray, ink_mask: np.ndarray) -> float:
    """Compute the fraction of absolute attribution mass falling on ink pixels."""
    attr = np.abs(attribution_map)
    total_mass = float(attr.sum())
    if total_mass < 1e-10:
        return 0.0
    ink_mass = float((attr * ink_mask).sum())
    return float(ink_mass / total_mass)


def save_ig_heatmaps(images, attributions, ink_masks, save_path, n: int = 6) -> None:
    """Save figure showing original pages, IG attribution maps, and ink masks."""
    n = min(n, len(images))
    fig, axes = plt.subplots(3, n, figsize=(3 * n, 9))
    if n == 1:
        axes = axes.reshape(3, 1)

    for i in range(n):
        axes[0, i].imshow(images[i], cmap="gray")
        axes[0, i].set_title(f"Original {i + 1}")
        axes[0, i].axis("off")

        attr = attributions[i]
        vmax = max(float(abs(attr.min())), float(abs(attr.max())), 1e-6)
        axes[1, i].imshow(attr, cmap="RdBu_r", vmin=-vmax, vmax=vmax)
        axes[1, i].set_title("IG Attribution")
        axes[1, i].axis("off")

        axes[2, i].imshow(images[i], cmap="gray", alpha=0.5)
        axes[2, i].imshow(ink_masks[i], cmap="Reds", alpha=0.4)
        axes[2, i].set_title("Ink Mask")
        axes[2, i].axis("off")

    fig.suptitle("Integrated Gradients Sanity Check\n⚠️ Screening tool, not diagnostic", fontsize=12)
    plt.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"IG heatmaps saved to {save_path}")


def run_ig_check(model, dataset, device, save_dir, n_samples: int = 6, steps: int = 10):
    """Run Integrated Gradients on PageDataset samples and compute ink mass fractions."""
    from src import preprocess

    print(f"\n=== Integrated Gradients Check ({n_samples} samples) ===")
    model = model.to(device)

    images_raw = []
    attributions = []
    ink_masks = []
    fractions = []

    for i in range(min(n_samples, len(dataset))):
        tensor, label, _, dataset_name = dataset[i]
        row = dataset.df.iloc[i]
        img_path = Path(row["path"])
        if not img_path.is_absolute():
            img_path = config.PROJECT_ROOT / img_path
        try:
            img = preprocess.load_image(img_path)
            raw_arr, _ = preprocess.prepare_page_array(img, dataset_name=str(dataset_name))
        except Exception as exc:
            print(f"  Skipping {img_path}: {exc}")
            continue

        paper_val = float(np.percentile(raw_arr, 90))
        mu = float(np.mean(raw_arr))
        sigma = float(np.std(raw_arr)) or 1.0
        baseline = torch.full_like(tensor, (paper_val - mu) / sigma)

        attr = integrated_gradients(model, tensor, baseline=baseline, steps=steps, device=device)
        attr_np = attr.squeeze().numpy()
        ink_mask = compute_ink_mask(raw_arr)
        frac = compute_ink_mass_fraction(attr_np, ink_mask)

        fractions.append(frac)
        images_raw.append(raw_arr)
        attributions.append(attr_np)
        ink_masks.append(ink_mask)
        print(f"  Sample {i}: label={int(label)}, ink_mass_fraction={frac:.3f}")

    mean_frac = float(np.mean(fractions)) if fractions else 0.0
    print(f"\n  Mean ink mass fraction: {mean_frac:.3f}")
    if images_raw:
        save_ig_heatmaps(images_raw, attributions, ink_masks, Path(save_dir) / "ig_heatmaps.png", n=n_samples)

    return {"fractions": fractions, "mean_fraction": mean_frac}


def run_ig_explanation(backbone: str = config.BACKBONE, run_dir: Optional[Path] = None):
    """Load fold-0 PageModel checkpoint and run an Integrated Gradients sanity check."""
    from src.data_loaders import PageDataset, get_d2_data, load_manifest
    from src.evaluate import make_serializable
    from src.model_page import create_page_model

    print("=" * 60)
    print(f"INTEGRATED GRADIENTS EXPLANATION ({backbone})")
    print("⚠️  This is a SCREENING tool, not a diagnostic instrument.")
    print("=" * 60)

    manifest_df = load_manifest()
    d2_df = get_d2_data(manifest_df)
    target_run_dir = Path(
        run_dir or (config.RUNS_DIR / f"{datetime.now().strftime('%Y%m%d_%H%M')}_ig_check")
    )
    target_run_dir.mkdir(parents=True, exist_ok=True)

    prefix = config.checkpoint_prefix_for(backbone)
    ckpt_path = config.CHECKPOINT_DIR / f"{prefix}_fold0_best.pt"
    if not ckpt_path.exists():
        print(f"No checkpoint found at {ckpt_path}. Train the model first.")
        return None

    state = torch.load(ckpt_path, map_location=config.DEVICE, weights_only=True)
    if isinstance(state, dict) and "model_state_dict" in state:
        state = state["model_state_dict"]
    model = create_page_model(backbone_name=backbone, pretrained=False)
    model.load_state_dict(state, strict=True)

    dataset = PageDataset(d2_df.head(6), augment_flag=False)
    results = run_ig_check(model, dataset, config.DEVICE, target_run_dir, n_samples=6)
    with open(target_run_dir / "ig_results.json", "w", encoding="utf-8") as f:
        json.dump(make_serializable(results), f, indent=2)
    return results


if __name__ == "__main__":
    run_ig_explanation()
