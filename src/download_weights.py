"""Utility script to ensure 5-fold ConvNeXt checkpoints are present.

If checkpoints are missing (e.g. during cloud deployment), this script downloads
them from the configured release URL (overridable via PRISM_WEIGHTS_BASE_URL).
"""

import os
from pathlib import Path
import sys
import urllib.request

from src import config

DEFAULT_RELEASE_BASE_URL = (
    "https://github.com/TanushReddy-Dev/"
    "An-Ensemble-ConvNeXt-Framework-for-Handwriting-Based-Dyslexia-Detection/"
    "releases/download/v1.0.0"
)
FOLDS = [f"convnext_fold{i}_best.pt" for i in range(config.K_FOLDS)]


def download_checkpoints_if_missing(checkpoint_dir: Path | None = None, base_url: str | None = None) -> None:
    target_dir = Path(checkpoint_dir or config.CHECKPOINT_DIR)
    target_dir.mkdir(parents=True, exist_ok=True)
    resolved_base = (
        base_url
        or os.environ.get("PRISM_WEIGHTS_BASE_URL", "").strip()
        or DEFAULT_RELEASE_BASE_URL
    ).rstrip("/")

    for filename in FOLDS:
        target_path = target_dir / filename
        if target_path.exists() and target_path.stat().st_size > 10_000_000:
            print(f"[OK] Checkpoint already present: {filename}")
            continue

        url = f"{resolved_base}/{filename}"
        print(f"[Downloading] {filename} from {url} ...")
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "PRISM-Downloader/1.0"})
            with urllib.request.urlopen(req, timeout=120) as resp, open(target_path, "wb") as f:
                total_bytes = 0
                while chunk := resp.read(1024 * 1024):
                    f.write(chunk)
                    total_bytes += len(chunk)
            print(f"[Success] Downloaded {filename} ({total_bytes / (1024 * 1024):.1f} MB)")
        except Exception as exc:
            print(f"[Error] Failed to download {filename}: {exc}", file=sys.stderr)
            if target_path.exists():
                target_path.unlink()
            raise


if __name__ == "__main__":
    download_checkpoints_if_missing()
