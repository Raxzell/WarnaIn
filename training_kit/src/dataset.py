"""
WarnaIn Training Kit — PyTorch Dataset & Deterministic Subsampling.
Self-contained inside training_kit/ (never resolves paths outside kit automatically).
"""

import glob
import os
import random
from typing import List, Optional, Tuple

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from src.utils import rgb_to_lab


VALID_EXTS = ("*.jpg", "*.jpeg", "*.png", "*.bmp", "*.webp")


def resolve_kit_data_dir(data_dir: Optional[str] = None) -> str:
    """
    Resolves dataset root strictly within provided --data_dir, Colab /content/data_splits,
    or paths inside training_kit/ itself (never searches parent repo automatically).
    """
    kit_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    candidates = []
    if data_dir:
        if os.path.isabs(data_dir):
            candidates.append(data_dir)
        else:
            candidates.append(os.path.abspath(data_dir))
            candidates.append(os.path.join(kit_root, data_dir))
    candidates.extend([
        "/content/data_splits",
        os.path.join(kit_root, "data_splits"),
        os.path.join(kit_root, "data", "splits"),
    ])

    for cand in candidates:
        if os.path.isdir(cand):
            return cand

    checked = "\n  - ".join(candidates)
    raise FileNotFoundError(
        "Dataset directory not found inside training_kit or Colab local disk. Checked:\n"
        f"  - {checked}\n"
        "Siapkan data via data/prepare_data.py dan ekstrak data_splits.zip sebelum training."
    )


class ColorizationDataset(Dataset):
    """
    CIE L*a*b* Colorization Dataset returning:
        L:  (1, 224, 224) float32 in [-1, 1]
        ab: (2, 224, 224) float32 in [-1, 1]
    Deterministic shuffling (seed=42) before max_samples ensures balanced
    coverage across all category subfolders.
    """

    def __init__(
        self,
        split_dir: str,
        image_size: Tuple[int, int] = (224, 224),
        is_training: bool = True,
        max_samples: Optional[int] = None,
        seed: int = 42,
    ):
        super().__init__()
        self.split_dir = split_dir
        self.image_size = image_size
        self.is_training = is_training
        self.seed = seed

        if not os.path.isdir(split_dir):
            raise FileNotFoundError(f"Split directory not found: {split_dir}")

        found: List[str] = []
        for ext in VALID_EXTS:
            found.extend(glob.glob(os.path.join(split_dir, ext)))
            found.extend(glob.glob(os.path.join(split_dir, "**", ext), recursive=True))

        # Sort canonically by relative path for cross-OS determinism
        rel_sorted = sorted(
            set(found),
            key=lambda p: os.path.relpath(p, split_dir).replace("\\", "/"),
        )

        if max_samples is not None and max_samples > 0 and max_samples < len(rel_sorted):
            rng = random.Random(seed)
            shuffled = list(rel_sorted)
            rng.shuffle(shuffled)
            self.image_paths = sorted(
                shuffled[:max_samples],
                key=lambda p: os.path.relpath(p, split_dir).replace("\\", "/"),
            )
        else:
            self.image_paths = rel_sorted

        if len(self.image_paths) == 0:
            raise RuntimeError(f"No valid images found in '{split_dir}'.")

    def __len__(self) -> int:
        return len(self.image_paths)

    def _apply_augmentations(self, image: Image.Image) -> Image.Image:
        if random.random() > 0.5:
            image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        if random.random() > 0.7:
            angle = random.uniform(-10.0, 10.0)
            image = image.rotate(angle, resample=Image.Resampling.BILINEAR)
        return image

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        img_path = self.image_paths[idx]
        with Image.open(img_path) as im:
            image = im.convert("RGB")

        if self.is_training:
            image = self._apply_augmentations(image)

        image = image.resize(self.image_size, Image.Resampling.BILINEAR)
        img_np = np.array(image, dtype=np.uint8)
        L_norm, ab_norm = rgb_to_lab(img_np)

        L_tensor = torch.from_numpy(L_norm.transpose(2, 0, 1)).float()
        ab_tensor = torch.from_numpy(ab_norm.transpose(2, 0, 1)).float()
        return L_tensor, ab_tensor
