"""Canonical 5-fold training pipeline for ConvNeXt-Tiny (primary) and ResNet-50 (fallback) Attention MIL."""

import argparse
from datetime import datetime
import json
from pathlib import Path
import random
from typing import Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

from src import config
from src.data_loaders import (
    build_group_splits,
    build_page_loaders,
    get_page_data,
    load_manifest,
    save_split_table,
)
from src.evaluate import (
    compute_confusion_matrix,
    compute_metrics,
    evaluate_pages,
    make_serializable,
)
from src.model_page import create_page_model


def seed_everything(seed: Optional[int] = None) -> None:
    """Set random seeds for reproducible training across folds."""
    resolved = config.SEED if seed is None else seed
    random.seed(resolved)
    np.random.seed(resolved)
    torch.manual_seed(resolved)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(resolved)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def compute_pos_weight(labels) -> torch.Tensor:
    """Compute positive class weight for BCEWithLogitsLoss from imbalanced labels."""
    labels_arr = np.asarray(labels)
    n_pos = float(labels_arr.sum())
    n_neg = float(len(labels_arr) - n_pos)
    if n_pos <= 0:
        return torch.tensor([1.0], dtype=torch.float32)
    return torch.tensor([n_neg / n_pos], dtype=torch.float32)


def train_one_epoch(model: nn.Module, loader, optimizer, criterion, device: torch.device) -> float:
    """Train one epoch on page bags (processed one page at a time for Attention MIL)."""
    model.train()
    total_loss = 0.0
    n_samples = 0
    for tensors, labels, _, _ in loader:
        for i in range(len(tensors)):
            page_tensor = tensors[i].to(device)
            label = labels[i].unsqueeze(0).to(device)
            optimizer.zero_grad()
            logit, _ = model(page_tensor)
            loss = criterion(logit.unsqueeze(0), label.unsqueeze(0))
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item())
            n_samples += 1
    return total_loss / max(n_samples, 1)


def train_page_fold(
    fold_idx: int,
    train_loader,
    val_loader,
    model: nn.Module,
    epochs: Optional[int] = None,
    lr: Optional[float] = None,
    device: Optional[torch.device] = None,
    checkpoint_dir: Optional[Path] = None,
    ckpt_prefix: Optional[str] = None,
):
    """Train one cross-validation fold with early stopping and save the best state dict."""
    n_epochs = config.EPOCHS if epochs is None else epochs
    learning_rate = config.LEARNING_RATE if lr is None else lr
    target_device = device or config.DEVICE
    target_ckpt_dir = Path(checkpoint_dir or config.CHECKPOINT_DIR)
    prefix = ckpt_prefix or config.checkpoint_prefix_for(
        getattr(getattr(model, "encoder", None), "backbone_name", config.BACKBONE)
    )

    train_labels = []
    for _, labels, _, _ in train_loader:
        train_labels.extend(labels.numpy().flatten().tolist())
    pos_w = compute_pos_weight(train_labels).to(target_device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_w)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=learning_rate, weight_decay=config.WEIGHT_DECAY
    )

    best_val_loss = float("inf")
    best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
    patience_counter = 0
    history = {"train_loss": [], "val_loss": [], "val_acc": []}

    print(f"\n=== Page Fold {fold_idx} training ({n_epochs} epochs, device={target_device}) ===")
    for epoch in range(n_epochs):
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, target_device)
        val_result = evaluate_pages(model, val_loader, target_device)
        val_loss = val_result["loss"]
        val_acc = val_result["accuracy"]

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        improved = val_loss < best_val_loss
        if improved:
            best_val_loss = val_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1

        marker = " *" if improved else ""
        print(
            f"  Epoch {epoch + 1:2d}/{n_epochs}  "
            f"train_loss={train_loss:.4f}  val_loss={val_loss:.4f}  val_acc={val_acc:.3f}{marker}"
        )

        if patience_counter >= config.EARLY_STOPPING_PATIENCE:
            print(f"  Early stopping at epoch {epoch + 1} (patience={config.EARLY_STOPPING_PATIENCE})")
            break

    target_ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = target_ckpt_dir / f"{prefix}_fold{fold_idx}_best.pt"
    torch.save(best_state, ckpt_path)
    print(f"  Best model saved to {ckpt_path} (val_loss={best_val_loss:.4f})")
    return history, best_state


def plot_page_training_curves(all_histories, save_path, backbone: str = config.BACKBONE) -> None:
    """Plot training/validation loss and validation accuracy curves across folds."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for i, h in enumerate(all_histories):
        epochs = range(1, len(h["train_loss"]) + 1)
        axes[0].plot(epochs, h["train_loss"], linestyle="--", alpha=0.6, label=f"Fold {i} Train")
        axes[0].plot(epochs, h["val_loss"], linestyle="-", label=f"Fold {i} Val")
        axes[1].plot(epochs, h["val_acc"], linestyle="-", label=f"Fold {i} Val Acc")

    axes[0].set_title("Page Model Loss per Epoch")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend(fontsize=8)
    axes[0].grid(True, alpha=0.3)

    axes[1].set_title("Page Model Validation Accuracy per Epoch")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend(fontsize=8)
    axes[1].grid(True, alpha=0.3)

    fig.suptitle(f"Page Branch ({backbone} + Attention MIL) Training Curves\n⚠️ Screening tool, not diagnostic", fontsize=12)
    plt.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"Saved training curves to {save_path}")


def save_attention_maps(page_tensors, attention_weights_list, save_path, n: int = 6) -> None:
    """Save visualization of Attention MIL patch weights beside preprocessed pages."""
    n = min(n, len(page_tensors))
    fig, axes = plt.subplots(2, n, figsize=(4 * n, 8))
    if n == 1:
        axes = axes.reshape(2, 1)

    for i in range(n):
        page = page_tensors[i]
        if hasattr(page, "numpy"):
            page = page.squeeze().numpy()

        axes[0, i].imshow(page, cmap="gray")
        axes[0, i].set_title(f"Page #{i + 1}", fontsize=10)
        axes[0, i].axis("off")

        attn = attention_weights_list[i]
        n_patches = len(attn)
        grid_side = int(np.ceil(np.sqrt(n_patches)))
        attn_grid = np.zeros(grid_side * grid_side)
        attn_grid[:n_patches] = attn
        attn_grid = attn_grid.reshape(grid_side, grid_side)

        axes[1, i].imshow(attn_grid, cmap="YlOrRd", interpolation="nearest")
        axes[1, i].set_title(f"Attention (max={attn.max():.3f})", fontsize=10)
        axes[1, i].axis("off")

    fig.suptitle("Page Attention MIL Weight Maps\n⚠️ Screening tool, not diagnostic", fontsize=12)
    plt.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"Attention maps saved to {save_path}")


def run_page_training(
    run_dir: Optional[Path] = None,
    backbone: Optional[str] = None,
    ckpt_prefix: Optional[str] = None,
    checkpoint_dir: Optional[Path] = None,
    epochs: Optional[int] = None,
):
    """Run grouped 5-fold cross-validation training and save checkpoints and summary metrics."""
    resolved_backbone = (backbone or config.BACKBONE).lower()
    if resolved_backbone not in config.SUPPORTED_BACKBONES:
        raise ValueError(
            f"Unsupported backbone '{resolved_backbone}'. Choose from: {', '.join(config.SUPPORTED_BACKBONES)}."
        )
    prefix = ckpt_prefix or config.checkpoint_prefix_for(resolved_backbone)
    target_ckpt_dir = Path(checkpoint_dir or config.CHECKPOINT_DIR)

    print("=" * 60)
    print(f"PAGE BRANCH TRAINING AND EVALUATION (Backbone: {resolved_backbone})")
    print("⚠️  This is a SCREENING tool, not a diagnostic instrument.")
    print("=" * 60)

    seed_everything()
    manifest_df = load_manifest()

    target_run_dir = Path(
        run_dir or (config.RUNS_DIR / f"{datetime.now().strftime('%Y%m%d_%H%M')}_{prefix}_page")
    )
    target_run_dir.mkdir(parents=True, exist_ok=True)

    page_df = get_page_data(manifest_df, include_d3=config.USE_D3_IN_TRAIN)
    print(f"Page training data: {len(page_df)} images (USE_D3_IN_TRAIN={config.USE_D3_IN_TRAIN})")

    splits = build_group_splits(page_df)
    save_split_table(splits, page_df, target_run_dir / "splits.csv")

    all_results = []
    all_histories = []
    sample_pages = []
    sample_attns = []

    for fold_idx in range(len(splits)):
        seed_everything()
        model = create_page_model(backbone_name=resolved_backbone, pretrained=True)
        train_loader, val_loader = build_page_loaders(fold_idx, page_df, splits)
        history, best_state = train_page_fold(
            fold_idx,
            train_loader,
            val_loader,
            model,
            epochs=epochs,
            checkpoint_dir=target_ckpt_dir,
            ckpt_prefix=prefix,
        )
        all_histories.append(history)

        model.load_state_dict(best_state)
        model = model.to(config.DEVICE)
        val_result = evaluate_pages(model, val_loader, config.DEVICE)

        metrics = compute_metrics(val_result["labels"], val_result["probabilities"])
        cm = compute_confusion_matrix(val_result["labels"], val_result["predictions"])

        if fold_idx == 0:
            idx_ptr = 0
            for tensors, _, _, _ in val_loader:
                for t in tensors:
                    if len(sample_pages) < 6 and idx_ptr < len(val_result["attention_weights"]):
                        sample_pages.append(t)
                        sample_attns.append(val_result["attention_weights"][idx_ptr])
                    idx_ptr += 1
                if len(sample_pages) >= 6:
                    break

        all_results.append({
            "fold": fold_idx,
            "metrics": metrics,
            "confusion_matrix": cm,
            "probabilities": val_result["probabilities"],
            "labels": val_result["labels"],
            "groups": val_result["groups"],
        })

    plot_page_training_curves(all_histories, target_run_dir / "training_curves.png", backbone=resolved_backbone)
    if sample_pages:
        save_attention_maps(sample_pages, sample_attns, target_run_dir / "attention_maps.png")

    accs = [r["metrics"]["accuracy"] for r in all_results]
    sens = [r["metrics"]["sensitivity"] for r in all_results]
    specs = [r["metrics"]["specificity"] for r in all_results]
    rocs = [r["metrics"]["roc_auc"] for r in all_results if not np.isnan(r["metrics"]["roc_auc"])]
    prs = [r["metrics"]["pr_auc"] for r in all_results if not np.isnan(r["metrics"]["pr_auc"])]

    print("\n" + "=" * 60)
    print("PAGE BRANCH CROSS-VALIDATION SUMMARY")
    print("=" * 60)
    print(f"  Mean Accuracy:    {np.mean(accs):.4f} ± {np.std(accs):.4f}")
    print(f"  Mean Sensitivity: {np.mean(sens):.4f} ± {np.std(sens):.4f}")
    print(f"  Mean Specificity: {np.mean(specs):.4f} ± {np.std(specs):.4f}")
    print(f"  Mean ROC-AUC:     {np.mean(rocs):.4f} ± {np.std(rocs):.4f}" if rocs else "  Mean ROC-AUC:     N/A")
    print(f"  Mean PR-AUC:      {np.mean(prs):.4f} ± {np.std(prs):.4f}" if prs else "  Mean PR-AUC:      N/A")

    summary = {
        "model": f"PageModel ({resolved_backbone} + AttentionMIL)",
        "backbone": resolved_backbone,
        "folds": len(splits),
        "mean_metrics": {
            "accuracy": float(np.mean(accs)),
            "std_accuracy": float(np.std(accs)),
            "sensitivity": float(np.mean(sens)),
            "specificity": float(np.mean(specs)),
            "roc_auc": float(np.mean(rocs)) if rocs else None,
            "pr_auc": float(np.mean(prs)) if prs else None,
        },
        "per_fold": [
            {
                "fold": r["fold"],
                "metrics": r["metrics"],
                "confusion_matrix": r["confusion_matrix"],
            }
            for r in all_results
        ],
        "disclaimer": "This is a SCREENING tool, not a diagnostic instrument.",
    }
    with open(target_run_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(make_serializable(summary), f, indent=2)
    print(f"\nResults saved to {target_run_dir}")
    print("⚠️  This is a SCREENING tool, not a diagnostic instrument.")
    return summary, target_run_dir


def main():
    parser = argparse.ArgumentParser(description="Train PRISM 5-fold PageModel ensemble.")
    parser.add_argument("--backbone", default=config.BACKBONE, choices=config.SUPPORTED_BACKBONES)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--checkpoint-dir", type=Path, default=None)
    parser.add_argument("--run-dir", type=Path, default=None)
    args = parser.parse_args()
    run_page_training(
        run_dir=args.run_dir,
        backbone=args.backbone,
        checkpoint_dir=args.checkpoint_dir,
        epochs=args.epochs,
    )


if __name__ == "__main__":
    main()
