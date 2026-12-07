"""Preprocessing: grayscale, invert, rule removal, resize+pad, normalize, augment, patch extraction."""

from pathlib import Path
from typing import Optional, Tuple, Union

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy import ndimage
import torch

from src import config


def load_image(path: Union[str, Path]) -> Image.Image:
    """Load an image from disk and return an RGB PIL Image."""
    with Image.open(path) as img:
        return img.convert("RGB")


def to_grayscale_float(img: Image.Image) -> np.ndarray:
    """Convert PIL Image to grayscale float32 numpy array in [0, 1]."""
    gray = img.convert("L")
    return np.array(gray, dtype=np.float32) / 255.0


def invert_image(img_array: np.ndarray) -> np.ndarray:
    """Invert pixel values so white-on-black becomes dark-on-light."""
    return 1.0 - img_array


def resize_with_padding(img_array: np.ndarray, target_size: Tuple[int, int]) -> np.ndarray:
    """Aspect-preserving resize with padding to target_size (H, W)."""
    target_h, target_w = target_size
    h, w = img_array.shape[:2]

    scale = min(target_h / h, target_w / w)
    new_h = max(1, int(h * scale))
    new_w = max(1, int(w * scale))

    pil_img = Image.fromarray((np.clip(img_array, 0.0, 1.0) * 255).astype(np.uint8), mode="L")
    pil_img = pil_img.resize((new_w, new_h), Image.BILINEAR)
    resized = np.array(pil_img, dtype=np.float32) / 255.0

    pad_val = float(np.mean(resized))
    padded = np.full((target_h, target_w), pad_val, dtype=np.float32)
    y_off = (target_h - new_h) // 2
    x_off = (target_w - new_w) // 2
    padded[y_off : y_off + new_h, x_off : x_off + new_w] = resized
    return padded


def remove_ruling_lines(img_array: np.ndarray, kernel_length: Optional[int] = None) -> np.ndarray:
    """Remove horizontal ruling lines via morphological opening while preserving lighting gradients."""
    if kernel_length is None:
        kernel_length = config.RULE_KERNEL_LENGTH
    inv = 1.0 - img_array
    h_opened = ndimage.grey_opening(inv, size=(1, kernel_length))
    # Enforce vertical line thinness (<= 5 px) to avoid subtracting smooth camera vignetting or shading
    v_opened = ndimage.grey_opening(h_opened, size=(5, 1))
    thin_lines = np.clip(h_opened - v_opened, 0.0, 1.0)
    return np.clip(img_array + thin_lines, 0.0, 1.0)


def normalize_contrast(img_array: np.ndarray) -> np.ndarray:
    """Subtract mean and divide by std, guarding against near-zero std."""
    mu = float(np.mean(img_array))
    sigma = float(np.std(img_array))
    if sigma < 1e-6:
        sigma = 1.0
    return (img_array - mu) / sigma


def augment(img_array: np.ndarray, rng: Optional[np.random.Generator] = None) -> np.ndarray:
    """Apply flip-free training augmentations: small rotation, scale, brightness/contrast jitter."""
    if rng is None:
        rng = np.random.default_rng(config.SEED)

    h, w = img_array.shape[:2]
    pil_img = Image.fromarray((np.clip(img_array, 0, 1) * 255).astype(np.uint8), mode="L")

    angle = float(rng.uniform(-config.AUGMENT_ROTATION, config.AUGMENT_ROTATION))
    pil_img = pil_img.rotate(
        angle, resample=Image.BILINEAR, fillcolor=int(np.mean(img_array) * 255)
    )

    scale = float(rng.uniform(*config.AUGMENT_SCALE))
    new_h, new_w = max(1, int(h * scale)), max(1, int(w * scale))
    pil_img = pil_img.resize((new_w, new_h), Image.BILINEAR)

    arr = np.array(pil_img, dtype=np.float32) / 255.0
    result = np.full((h, w), float(np.mean(arr)), dtype=np.float32)
    paste_h = min(new_h, h)
    paste_w = min(new_w, w)
    y_off = max(0, (h - new_h) // 2)
    x_off = max(0, (w - new_w) // 2)
    src_y = max(0, (new_h - h) // 2)
    src_x = max(0, (new_w - w) // 2)
    result[y_off : y_off + paste_h, x_off : x_off + paste_w] = arr[
        src_y : src_y + paste_h, src_x : src_x + paste_w
    ]

    brightness_delta = float(rng.uniform(-config.AUGMENT_BRIGHTNESS, config.AUGMENT_BRIGHTNESS))
    result = result + brightness_delta

    contrast_factor = 1.0 + float(rng.uniform(-config.AUGMENT_CONTRAST, config.AUGMENT_CONTRAST))
    mu = np.mean(result)
    result = mu + contrast_factor * (result - mu)

    return np.clip(result, 0.0, 1.0).astype(np.float32)


def prepare_page_array(
    img: Image.Image,
    dataset_name: Optional[str] = None,
    invert_if_white_ink: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """Run deterministic spatial preprocessing before optional augmentation & normalization.

    Returns:
        (padded_arr, clean_gray_arr) where both are float32 arrays in [0, 1].
    """
    gray_arr = to_grayscale_float(img)

    if dataset_name == "D2" or (invert_if_white_ink and float(np.mean(gray_arr)) < 0.35):
        gray_arr = invert_image(gray_arr)

    if config.REMOVE_RULES:
        gray_arr = remove_ruling_lines(gray_arr)

    padded_arr = resize_with_padding(gray_arr, config.PAGE_SIZE)
    return padded_arr, gray_arr


def finalize_page_tensor(
    padded_arr: np.ndarray,
    augment_flag: bool = False,
    rng: Optional[np.random.Generator] = None,
) -> torch.Tensor:
    """Apply optional augmentation and z-score contrast normalization, returning (1, H, W) tensor."""
    arr = augment(padded_arr, rng=rng) if augment_flag else padded_arr
    norm_arr = normalize_contrast(arr)
    return torch.from_numpy(norm_arr).unsqueeze(0).float()


def preprocess_page(
    path: Union[str, Path],
    dataset_name: Optional[str] = None,
    augment_flag: bool = False,
    rng: Optional[np.random.Generator] = None,
    invert_if_white_ink: bool = False,
) -> torch.Tensor:
    """Full pipeline for a page image: load, grayscale, [invert], [remove rules], resize+pad, [augment], normalize."""
    img = load_image(path)
    padded_arr, _ = prepare_page_array(
        img, dataset_name=dataset_name, invert_if_white_ink=invert_if_white_ink
    )
    return finalize_page_tensor(padded_arr, augment_flag=augment_flag, rng=rng)


def page_patch_regions(height: int, width: int, patch_size: Optional[int] = None, stride: Optional[int] = None):
    """Return patch bounds in model order, or the full page for a smaller input."""
    if patch_size is None:
        patch_size = config.PATCH_SIZE
    if stride is None:
        stride = config.PATCH_STRIDE

    regions = [
        (y, x, y + patch_size, x + patch_size)
        for y in range(0, height - patch_size + 1, stride)
        for x in range(0, width - patch_size + 1, stride)
    ]
    return regions or [(0, 0, height, width)]


def extract_patches(
    page_tensor: torch.Tensor,
    patch_size: Optional[int] = None,
    stride: Optional[int] = None,
) -> torch.Tensor:
    """Extract overlapping patches from a page tensor (1, H, W)."""
    if patch_size is None:
        patch_size = config.PATCH_SIZE

    _, height, width = page_tensor.shape
    patches = []
    for top, left, bottom, right in page_patch_regions(height, width, patch_size, stride):
        patch = page_tensor[:, top:bottom, left:right]
        if patch.shape[-2:] != (patch_size, patch_size):
            patch = torch.nn.functional.interpolate(
                patch.unsqueeze(0), size=(patch_size, patch_size), mode="bilinear", align_corners=False
            ).squeeze(0)
        patches.append(patch)
    return torch.stack(patches)  # (N, 1, patch_size, patch_size)


def save_preprocessing_grid(images_before, images_after, save_path, title="Preprocessing Comparison"):
    """Save a matplotlib grid showing raw vs preprocessed images."""
    n = len(images_before)
    fig, axes = plt.subplots(2, n, figsize=(3 * n, 6))
    if n == 1:
        axes = axes.reshape(2, 1)
    for i in range(n):
        axes[0, i].imshow(images_before[i], cmap="gray")
        axes[0, i].set_title(f"Raw {i+1}")
        axes[0, i].axis("off")
        axes[1, i].imshow(images_after[i], cmap="gray")
        axes[1, i].set_title(f"Processed {i+1}")
        axes[1, i].axis("off")
    fig.suptitle(title)
    plt.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"Saved preprocessing grid to {save_path}")
