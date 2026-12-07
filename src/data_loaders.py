"""Data loading: read manifest, validate labels/paths, build PageDatasets and grouped K-fold splits."""

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
import torch
from torch.utils.data import DataLoader, Dataset

from src import config
from src import preprocess

REQUIRED_MANIFEST_COLUMNS = {"dataset", "label", "path", "group_proxy"}


def load_manifest(path: Optional[Path] = None) -> pd.DataFrame:
    """Load and validate manifest_clean.csv."""
    manifest_path = Path(path) if path is not None else config.MANIFEST_CLEAN
    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest file not found: {manifest_path}")

    df = pd.read_csv(manifest_path)
    missing_cols = REQUIRED_MANIFEST_COLUMNS - set(df.columns)
    if missing_cols:
        raise ValueError(f"Manifest missing required columns: {sorted(missing_cols)}")

    if df["label"].isna().any():
        raise ValueError("Manifest contains missing label values.")
    unique_labels = set(df["label"].astype(int).unique())
    if not unique_labels.issubset({0, 1}):
        raise ValueError(f"Manifest labels must be binary {{0, 1}}, found: {sorted(unique_labels)}")

    print("=== Manifest loaded ===")
    print(f"  Total images: {len(df)}")
    for ds in sorted(df["dataset"].unique()):
        sub = df[df["dataset"] == ds]
        pos = int((sub["label"] == 1).sum())
        neg = int((sub["label"] == 0).sum())
        print(f"  {ds}: {len(sub)} images (pos={pos}, neg={neg})")
    return df


def get_page_data(manifest_df: pd.DataFrame, include_d3: bool = False) -> pd.DataFrame:
    """Filter manifest to page datasets: D2, and optionally D3."""
    datasets = ["D2"]
    if include_d3:
        datasets.append("D3")
    return manifest_df[manifest_df["dataset"].isin(datasets)].reset_index(drop=True)


def get_d2_data(manifest_df: pd.DataFrame) -> pd.DataFrame:
    """Filter manifest to D2 (Malay lines) only."""
    return manifest_df[manifest_df["dataset"] == "D2"].reset_index(drop=True)


def get_d3_data(manifest_df: pd.DataFrame) -> pd.DataFrame:
    """Filter manifest to D3 (held-out multilingual pages) only."""
    return manifest_df[manifest_df["dataset"] == "D3"].reset_index(drop=True)


def build_group_splits(df: pd.DataFrame, k: Optional[int] = None, seed: Optional[int] = None):
    """Build grouped k-fold splits by group_proxy; unknown groups get unique per-image groups."""
    if k is None:
        k = config.K_FOLDS
    if seed is None:
        seed = config.SEED  # Preserved in signature for deterministic grouping compatibility

    groups = df["group_proxy"].fillna("unknown").astype(str)
    unknown_mask = groups == "unknown"
    unique_known = groups[~unknown_mask].unique()
    group_map = {g: i for i, g in enumerate(unique_known)}
    next_group_id = len(group_map)

    numeric_groups = np.zeros(len(df), dtype=int)
    for idx in range(len(df)):
        g = groups.iloc[idx]
        if g == "unknown":
            numeric_groups[idx] = next_group_id
            next_group_id += 1
        else:
            numeric_groups[idx] = group_map[g]

    gkf = GroupKFold(n_splits=k)
    labels = df["label"].astype(int).values
    splits = []
    for fold_idx, (train_idx, val_idx) in enumerate(gkf.split(df, labels, numeric_groups)):
        train_groups = set(groups.iloc[train_idx]) - {"unknown"}
        val_groups = set(groups.iloc[val_idx]) - {"unknown"}
        overlap = train_groups & val_groups
        if overlap:
            raise RuntimeError(f"Writer/group leakage detected in fold {fold_idx}: {overlap}")
        train_labels = labels[train_idx]
        val_labels = labels[val_idx]
        print(
            f"  Fold {fold_idx}: train={len(train_idx)} (pos={train_labels.sum()}, "
            f"neg={len(train_labels) - train_labels.sum()})  "
            f"val={len(val_idx)} (pos={val_labels.sum()}, neg={len(val_labels) - val_labels.sum()})"
        )
        splits.append((train_idx, val_idx))
    return splits


def save_split_table(splits, df: pd.DataFrame, save_path) -> None:
    """Save CSV showing which groups are assigned to each fold."""
    rows = []
    for fold_idx, (train_idx, val_idx) in enumerate(splits):
        for split_name, indices in (("train", train_idx), ("val", val_idx)):
            for idx in indices:
                rows.append({
                    "fold": fold_idx,
                    "split": split_name,
                    "group_proxy": df.iloc[idx]["group_proxy"],
                    "label": df.iloc[idx]["label"],
                    "path": df.iloc[idx]["path"],
                })
    split_df = pd.DataFrame(rows)
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    split_df.to_csv(save_path, index=False)
    print(f"Saved split table to {save_path}")


class PageDataset(Dataset):
    """PyTorch dataset for page images (D2 or D3) with deterministic in-memory caching."""

    def __init__(
        self,
        df: pd.DataFrame,
        augment_flag: bool = False,
        seed: Optional[int] = None,
        strict: bool = True,
    ):
        self.df = df.reset_index(drop=True)
        self.augment_flag = augment_flag
        self.rng = np.random.default_rng(seed if seed is not None else config.SEED)
        self.cache = []

        for idx in range(len(self.df)):
            row = self.df.iloc[idx]
            img_path = Path(row["path"])
            if not img_path.is_absolute():
                img_path = config.PROJECT_ROOT / img_path
            dataset_name = str(row["dataset"])
            try:
                if not img_path.exists():
                    raise FileNotFoundError(f"Missing dataset image: {img_path}")
                img = preprocess.load_image(img_path)
                padded_arr, _ = preprocess.prepare_page_array(
                    img, dataset_name=dataset_name, invert_if_white_ink=False
                )
            except Exception as exc:
                if strict:
                    raise RuntimeError(f"Failed to load dataset sample {img_path}: {exc}") from exc
                print(f"  WARNING: failed to load {img_path}: {exc}")
                padded_arr = np.zeros(config.PAGE_SIZE, dtype=np.float32)
            self.cache.append(padded_arr)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        dataset_name = row["dataset"]
        padded_arr = self.cache[idx]
        rng = (
            np.random.default_rng(int(self.rng.integers(0, 2**31)) + idx)
            if self.augment_flag
            else None
        )
        tensor = preprocess.finalize_page_tensor(
            padded_arr, augment_flag=self.augment_flag, rng=rng
        )
        label = torch.tensor(float(row["label"]), dtype=torch.float32)
        return tensor, label, row["group_proxy"], dataset_name


def _page_collate_fn(batch):
    """Custom collate: preserve per-page tensors in a list alongside stacked labels."""
    tensors = [item[0] for item in batch]
    labels = torch.stack([item[1] for item in batch])
    groups = [item[2] for item in batch]
    datasets = [item[3] for item in batch]
    return tensors, labels, groups, datasets


def build_page_loaders(
    fold_idx: int,
    page_df: pd.DataFrame,
    splits,
    batch_size: Optional[int] = None,
    strict: bool = True,
):
    """Build train and val DataLoaders for one fold of the page branch."""
    if batch_size is None:
        batch_size = config.BATCH_SIZE
    train_idx, val_idx = splits[fold_idx]
    train_ds = PageDataset(page_df.iloc[train_idx], augment_flag=True, strict=strict)
    val_ds = PageDataset(page_df.iloc[val_idx], augment_flag=False, strict=strict)
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=config.NUM_WORKERS,
        collate_fn=_page_collate_fn,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=config.NUM_WORKERS,
        collate_fn=_page_collate_fn,
    )
    return train_loader, val_loader
