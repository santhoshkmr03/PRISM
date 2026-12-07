"""Evaluation utilities: metrics, confusion matrix, shortcut checks, and 5-fold ensemble evaluation."""

import argparse
from collections import defaultdict
from datetime import datetime
import json
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix as sk_confusion_matrix,
    recall_score,
    roc_auc_score,
)
import torch
import torch.nn as nn

from src import config
from src.data_loaders import (
    PageDataset,
    _page_collate_fn,
    build_group_splits,
    build_page_loaders,
    get_d3_data,
    get_page_data,
    load_manifest,
)
from src.model_page import create_page_model
from src.preprocess import load_image, to_grayscale_float
from torch.utils.data import DataLoader


def make_serializable(obj):
    """Recursively convert numpy and non-standard types to native Python types."""
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, dict):
        return {str(k): make_serializable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [make_serializable(v) for v in obj]
    return obj


def compute_metrics(labels, probabilities, threshold: float = config.SCREENING_THRESHOLD) -> Dict[str, float]:
    """Compute accuracy, sensitivity, specificity, ROC-AUC, and PR-AUC."""
    labels_arr = np.asarray(labels)
    probs_arr = np.asarray(probabilities)
    preds = (probs_arr >= threshold).astype(int)

    acc = accuracy_score(labels_arr, preds)
    sens = recall_score(labels_arr, preds, zero_division=0)
    spec = recall_score(labels_arr, preds, pos_label=0, zero_division=0)

    try:
        roc = roc_auc_score(labels_arr, probs_arr)
    except ValueError:
        roc = float("nan")

    try:
        pr = average_precision_score(labels_arr, probs_arr)
    except ValueError:
        pr = float("nan")

    return {
        "accuracy": float(acc),
        "sensitivity": float(sens),
        "specificity": float(spec),
        "roc_auc": float(roc),
        "pr_auc": float(pr),
    }


def compute_confusion_matrix(labels, predictions) -> Dict[str, int]:
    """Return confusion matrix components as a dict."""
    cm = sk_confusion_matrix(np.asarray(labels), np.asarray(predictions), labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    return {"TP": int(tp), "FP": int(fp), "TN": int(tn), "FN": int(fn)}


def compute_grouped_metrics(
    labels,
    probabilities,
    groups,
    threshold: float = config.SCREENING_THRESHOLD,
) -> Dict[str, float]:
    """Aggregate predictions by writer/group proxy, then compute metrics."""
    group_probs = defaultdict(list)
    group_labels = defaultdict(list)
    for label, prob, group in zip(labels, probabilities, groups):
        group_probs[group].append(prob)
        group_labels[group].append(label)

    g_probs = []
    g_labels = []
    for group in group_probs:
        avg_prob = np.mean(group_probs[group])
        counts = np.bincount([int(l) for l in group_labels[group]], minlength=2)
        majority = int(np.argmax(counts))
        g_probs.append(avg_prob)
        g_labels.append(majority)

    return compute_metrics(g_labels, g_probs, threshold=threshold)


def evaluate_pages(model: nn.Module, loader: DataLoader, device: Optional[torch.device] = None) -> Dict:
    """Evaluate a single PageModel on a DataLoader and return probabilities, predictions, and attention."""
    target_device = device or config.DEVICE
    model.eval()
    all_probs: List[float] = []
    all_labels: List[float] = []
    all_groups = []
    all_attn = []
    total_loss = 0.0
    n_samples = 0
    criterion = nn.BCEWithLogitsLoss()

    with torch.no_grad():
        for tensors, labels, groups, _ in loader:
            for i in range(len(tensors)):
                page_tensor = tensors[i].to(target_device)
                label = labels[i].unsqueeze(0).to(target_device)
                logit, attn_weights = model(page_tensor)
                loss = criterion(logit.unsqueeze(0), label.unsqueeze(0))
                total_loss += float(loss.item())
                n_samples += 1
                prob = float(torch.sigmoid(logit).cpu().item())
                all_probs.append(prob)
                all_labels.append(float(labels[i].item()))
                all_groups.append(groups[i])
                all_attn.append(attn_weights.cpu().numpy())

    avg_loss = total_loss / max(n_samples, 1)
    preds = [1 if p >= config.SCREENING_THRESHOLD else 0 for p in all_probs]
    acc = sum(1 for p, l in zip(preds, all_labels) if p == l) / max(len(preds), 1)
    return {
        "loss": avg_loss,
        "accuracy": float(acc),
        "predictions": preds,
        "probabilities": all_probs,
        "labels": all_labels,
        "groups": all_groups,
        "attention_weights": all_attn,
    }


def load_ensemble_models(
    backbone: str,
    checkpoint_dir: Optional[Path] = None,
    device: Optional[torch.device] = None,
):
    """Load all available fold checkpoints strictly matching the requested backbone."""
    target_dir = Path(checkpoint_dir or config.CHECKPOINT_DIR)
    target_device = device or config.DEVICE
    prefix = config.checkpoint_prefix_for(backbone)
    models_loaded = []

    for fold in range(config.K_FOLDS):
        ckpt_path = target_dir / f"{prefix}_fold{fold}_best.pt"
        if not ckpt_path.exists():
            continue
        state = torch.load(ckpt_path, map_location=target_device, weights_only=True)
        if isinstance(state, dict) and "model_state_dict" in state:
            if state.get("backbone") and state["backbone"] != backbone:
                raise RuntimeError(
                    f"Checkpoint {ckpt_path} declares backbone '{state['backbone']}', expected '{backbone}'."
                )
            state = state["model_state_dict"]
        model = create_page_model(
            backbone_name=backbone, pretrained=False, device=target_device, verbose=False
        )
        model.load_state_dict(state, strict=True)
        model.eval()
        models_loaded.append(model)

    return models_loaded


def evaluate_ensemble_on_loader(
    models_list,
    loader: DataLoader,
    device: Optional[torch.device] = None,
) -> Dict:
    """Evaluate a list of fold models via soft-voting probability averaging."""
    if not models_list:
        raise RuntimeError("Cannot evaluate an empty model ensemble.")
    target_device = device or config.DEVICE
    labels: List[float] = []
    mean_probs: List[float] = []
    fold_spreads: List[float] = []

    with torch.no_grad():
        for tensors, batch_labels, _, _ in loader:
            for i in range(len(tensors)):
                page = tensors[i].to(target_device)
                labels.append(float(batch_labels[i].item()))
                fold_p = [float(torch.sigmoid(m(page)[0]).cpu().item()) for m in models_list]
                mean_probs.append(float(np.mean(fold_p)))
                fold_spreads.append(float(np.max(fold_p) - np.min(fold_p)))

    metrics = compute_metrics(labels, mean_probs)
    preds = [1 if p >= config.SCREENING_THRESHOLD else 0 for p in mean_probs]
    cm = compute_confusion_matrix(labels, preds)
    return {
        "labels": labels,
        "probabilities": mean_probs,
        "predictions": preds,
        "mean_fold_spread": float(np.mean(fold_spreads)) if fold_spreads else 0.0,
        "metrics": metrics,
        "confusion_matrix": cm,
    }


def shortcut_check(manifest_df: pd.DataFrame, max_samples: int = 200) -> Dict:
    """Train a logistic regression on background stats only and report AUC."""
    print("\n=== SHORTCUT CHECK ===")
    print("Training a classifier on image background statistics only...")

    pos = manifest_df[manifest_df["label"] == 1]
    neg = manifest_df[manifest_df["label"] == 0]
    n_per_class = max_samples // 2
    sample_df = pd.concat([
        pos.sample(min(n_per_class, len(pos)), random_state=config.SEED),
        neg.sample(min(n_per_class, len(neg)), random_state=config.SEED),
    ]).sample(frac=1.0, random_state=config.SEED).reset_index(drop=True)

    features = []
    labels = []
    for _, row in sample_df.iterrows():
        img_path = Path(row["path"])
        if not img_path.is_absolute():
            img_path = config.PROJECT_ROOT / img_path
        try:
            img = load_image(img_path)
            arr = to_grayscale_float(img)
            h, w = arr.shape
            features.append([float(np.mean(arr)), float(np.std(arr)), w / max(h, 1), h, w])
            labels.append(int(row["label"]))
        except Exception:
            continue

    if len(features) < 10 or len(set(labels)) < 2:
        print("  Not enough multi-class images to run shortcut check.")
        return {
            "auc": float("nan"),
            "background_auc": float("nan"),
            "flag": False,
            "interpretation": "Not enough images",
            "n_samples": len(features),
        }

    clf = LogisticRegression(max_iter=1000, random_state=config.SEED)
    clf.fit(np.array(features), np.array(labels))
    probs = clf.predict_proba(np.array(features))[:, 1]

    try:
        auc = float(roc_auc_score(np.array(labels), probs))
    except ValueError:
        auc = float("nan")

    flag = bool(not np.isnan(auc) and auc > 0.65)
    print(f"  Background-only classifier AUC: {auc:.3f}")
    interpretation = (
        "WARNING: Possible paper/background shortcut (AUC > 0.65)"
        if flag
        else "OK: No strong shortcut detected."
    )
    print(f"  {interpretation}")
    return {
        "auc": auc,
        "background_auc": auc,
        "flag": flag,
        "interpretation": interpretation,
        "n_samples": len(features),
    }


def print_metrics_table(results_dict: Dict, title: str = "Metrics") -> None:
    """Pretty-print a metrics dictionary."""
    print(f"\n  {title}")
    print(f"  {'─' * 40}")
    for key, value in results_dict.items():
        if isinstance(value, float):
            print(f"  {key:20s}: {value:.4f}")
        else:
            print(f"  {key:20s}: {value}")


def run_evaluation(
    backbone: str = config.BACKBONE,
    checkpoint_dir: Optional[Path] = None,
    run_dir: Optional[Path] = None,
):
    """Run grouped CV fold evaluation, background shortcut audit, and held-out D3 ensemble evaluation."""
    print("=" * 60)
    print(f"EVALUATION — PRISM HANDWRITING SCREENING ({backbone})")
    print("⚠️  This is a SCREENING tool, not a diagnostic instrument.")
    print("=" * 60)

    target_ckpt_dir = Path(checkpoint_dir or config.CHECKPOINT_DIR)
    target_run_dir = Path(
        run_dir or (config.RUNS_DIR / f"{datetime.now().strftime('%Y%m%d_%H%M')}_evaluation_{backbone}")
    )
    target_run_dir.mkdir(parents=True, exist_ok=True)

    manifest_df = load_manifest()
    page_df = get_page_data(manifest_df, include_d3=config.USE_D3_IN_TRAIN)
    page_splits = build_group_splits(page_df)
    prefix = config.checkpoint_prefix_for(backbone)

    fold_results = []
    for fold_idx in range(len(page_splits)):
        ckpt_path = target_ckpt_dir / f"{prefix}_fold{fold_idx}_best.pt"
        if not ckpt_path.exists():
            print(f"  Fold {fold_idx}: checkpoint not found at {ckpt_path}, skipping")
            continue
        state = torch.load(ckpt_path, map_location=config.DEVICE, weights_only=True)
        if isinstance(state, dict) and "model_state_dict" in state:
            state = state["model_state_dict"]
        model = create_page_model(backbone_name=backbone, pretrained=False)
        model.load_state_dict(state, strict=True)
        _, val_loader = build_page_loaders(fold_idx, page_df, page_splits)
        val_res = evaluate_pages(model, val_loader, config.DEVICE)
        if len(set(val_res["labels"])) >= 2:
            metrics = compute_metrics(val_res["labels"], val_res["probabilities"])
            cm = compute_confusion_matrix(val_res["labels"], val_res["predictions"])
            print_metrics_table(metrics, f"{backbone} Fold {fold_idx}")
            fold_results.append({"fold": fold_idx, "metrics": metrics, "confusion_matrix": cm})

    shortcut_result = shortcut_check(page_df if len(page_df) else manifest_df)

    d3_eval = None
    d3_df = get_d3_data(manifest_df)
    ensemble_models = load_ensemble_models(backbone, checkpoint_dir=target_ckpt_dir)
    if len(d3_df) > 0 and ensemble_models and not config.USE_D3_IN_TRAIN:
        print(f"\n--- Held-out D3 Ensemble Evaluation ({len(ensemble_models)} folds) ---")
        d3_loader = DataLoader(
            PageDataset(d3_df, augment_flag=False),
            batch_size=1,
            shuffle=False,
            collate_fn=_page_collate_fn,
        )
        d3_eval = evaluate_ensemble_on_loader(ensemble_models, d3_loader, config.DEVICE)
        print_metrics_table(d3_eval["metrics"], f"Held-out D3 ({backbone} Ensemble)")
        print(f"  Confusion matrix: {d3_eval['confusion_matrix']}")

    results_summary = {
        "backbone": backbone,
        "page_folds": fold_results,
        "d3_ensemble": (
            {
                "models_loaded": len(ensemble_models),
                "metrics": d3_eval["metrics"],
                "confusion_matrix": d3_eval["confusion_matrix"],
                "mean_fold_spread": d3_eval["mean_fold_spread"],
            }
            if d3_eval
            else None
        ),
        "shortcut_check": shortcut_result,
        "disclaimer": "This is a SCREENING tool, not a diagnostic instrument.",
    }
    out_file = target_run_dir / "evaluation_results.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(make_serializable(results_summary), f, indent=2)
    print(f"\nResults saved to {out_file}")
    return results_summary


def main():
    parser = argparse.ArgumentParser(description="Evaluate PRISM 5-fold PageModel ensemble.")
    parser.add_argument("--backbone", default=config.BACKBONE, choices=config.SUPPORTED_BACKBONES)
    parser.add_argument("--checkpoint-dir", type=Path, default=None)
    parser.add_argument("--run-dir", type=Path, default=None)
    args = parser.parse_args()
    run_evaluation(backbone=args.backbone, checkpoint_dir=args.checkpoint_dir, run_dir=args.run_dir)


if __name__ == "__main__":
    main()
